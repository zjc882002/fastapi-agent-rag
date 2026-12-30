"""用内存 SQLite 执行真实读写和回滚，仅转换两处 MySQL 特有语法。"""

import sqlite3
import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from memory.store import ChatStore
from utils.deadline import Deadline


class Database:
    def __init__(self):
        # 测试专用的内存数据库连接，允许接口测试线程访问同一份数据。
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE chat_message(
                id INTEGER PRIMARY KEY, session_id TEXT, user_id INTEGER, role INTEGER,
                content TEXT, tool_calls TEXT, tool_call_id TEXT,
                status INTEGER DEFAULT 1, summarized INTEGER DEFAULT 0);
            CREATE TABLE chat_summary(session_id TEXT PRIMARY KEY, summary TEXT);
        """)
        self.queries = []  # 记录执行过的 SQL，便于检查命中缓存后查询了几次数据库

    def connection(self):
        return self

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def close(self):
        pass

    def begin(self):
        self.db.execute("BEGIN")

    def commit(self):
        self.db.commit()

    def rollback(self):
        self.db.rollback()

    def execute(self, sql, params):
        self.queries.append(sql)
        sql = sql.replace("ON DUPLICATE KEY UPDATE summary=VALUES(summary)",
                          "ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary")
        if sql.endswith("id IN %s"):
            ids = params[-1]
            sql = sql[:-2] + "(" + ",".join("?" for _ in ids) + ")"
            params = (*params[:-1], *ids)
        self.cur = self.db.execute(sql.replace("%s", "?"), params)
        self.lastrowid = self.cur.lastrowid

    def fetchone(self):
        return self.cur.fetchone()

    def fetchall(self):
        return self.cur.fetchall()


def make_store():
    store = ChatStore.__new__(ChatStore)
    store.pool = Database()
    cache = {}
    store.redis = Mock()
    store.redis.get.side_effect = cache.get
    store.redis.setex.side_effect = lambda k, ttl, v: cache.update({k: v})
    store.ttl, store.limit = 60, 500
    return store


def pair(text):
    return [HumanMessage(content=text), AIMessage(content="ok")]


class ChatStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = make_store()
        self.addCleanup(self.store.pool.db.close)
        self.turn = pair("first")
        self.store.save("s", 1, "", [], self.turn, [])

    def load(self):
        return self.store.load("s", 1)

    def test_warm_snapshot_only_checks_version_and_owner(self):
        self.store.pool.queries.clear()
        self.assertEqual(self.load()[1], self.turn)
        self.assertEqual(len(self.store.pool.queries), 1)

    def test_another_user_cannot_read_cached_history(self):
        with self.assertRaises(PermissionError):
            self.store.load("s", 2)
        self.store.redis.get.assert_not_called()

    def test_deactivated_message_is_not_returned_from_cache(self):
        db = self.store.pool.db
        db.execute("UPDATE chat_message SET status=0 WHERE id=1")
        db.commit()
        self.assertEqual([m.id for m in self.load()[1]], ["2"])

    def test_mixed_legacy_history_is_rejected(self):
        self.store.pool.db.execute("UPDATE chat_message SET user_id=2 WHERE id=1")
        self.store.pool.db.commit()
        for uid in [1, 2]:
            with self.assertRaises(PermissionError):
                self.store.load("s", uid)

    def test_missing_empty_or_corrupt_cache_recovers(self):
        for value in [None, "", "bad json", "[]", '[null, []]']:
            with self.subTest(value=value):
                self.store.redis.get.side_effect = None
                self.store.redis.get.return_value = value
                self.assertEqual(self.load()[1], self.turn)

    def test_redis_unavailable(self):
        self.store.redis.get.side_effect = ConnectionError()
        self.store.redis.setex.side_effect = ConnectionError()
        self.assertEqual(self.load()[1], self.turn)

    def test_stale_snapshot_cannot_hide_message_after_failed_write(self):
        self.store.redis.setex.side_effect = ConnectionError()
        second = pair("second")
        self.store.save("s", 1, "", self.turn, second, [])
        self.assertEqual(self.load()[1], self.turn + second)

    def test_failed_cache_update_does_not_restore_old_summary(self):
        self.store.redis.setex.side_effect = ConnectionError()
        second = pair("second")
        self.store.save("s", 1, "new", [], second, ["1", "2"])
        self.assertEqual(self.load(), ("new", second))

    def test_insert_failure_rolls_back_summary_and_message_flags(self):
        db = self.store.pool.db
        db.execute("""CREATE TRIGGER fail BEFORE INSERT ON chat_message
                      BEGIN SELECT RAISE(ABORT, 'failed'); END""")
        self.store.redis.setex.reset_mock()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.save("s", 1, "new", [], pair("q"), ["1", "2"])
        self.store.redis.setex.assert_not_called()
        self.store.redis.get.side_effect = ConnectionError()
        self.assertEqual(self.load(), ("", self.turn))

    def test_deadline_during_insert_rolls_back_before_commit(self):
        deadline = Deadline(60)
        db = self.store.pool.db
        db.create_function("cancel_timer", 0, deadline.cancel)
        db.execute("""CREATE TRIGGER expire AFTER INSERT ON chat_message WHEN NEW.role=2
                      BEGIN SELECT cancel_timer(); END""")
        with self.assertRaises(TimeoutError):
            self.store.save("s", 1, "new", [], pair("q"), ["1", "2"], deadline=deadline)
        self.store.redis.get.side_effect = ConnectionError()
        self.assertEqual(self.load(), ("", self.turn))

    def test_snapshot_and_database_keep_tool_ids_and_arguments(self):
        call = dict(name="calculate", id="t1", args={"expression": "1+1"})
        group = [HumanMessage(content="calculate"), AIMessage(content="", tool_calls=[call]),
                 ToolMessage(content="2", tool_call_id="t1"), AIMessage(content="2")]
        self.store.save("s", 1, "summary", [], group, ["1", "2"])
        for source in ("cache", "database"):
            with self.subTest(source=source):
                summary, messages = self.load()
                self.assertEqual(summary, "summary")
                self.assertEqual(messages[1].tool_calls[0]["args"], call["args"])
                self.assertEqual(messages[2].tool_call_id, "t1")
                self.assertEqual([m.id for m in messages], ["3", "4", "5", "6"])
                self.store.redis.get.side_effect = ConnectionError()

    def test_tool_status_round_trip_and_legacy_error(self):
        group = [ToolMessage(content="timeout", status="error", tool_call_id="fail"),
                 ToolMessage(content="[Error] 只是引用", tool_call_id="ok")]
        self.store.save("s", 1, "", self.turn, group, [])
        for source in ("cache", "database"):
            with self.subTest(source=source):
                self.assertEqual([m.status for m in self.load()[1][-2:]], ["error", "success"])
                self.store.redis.get.side_effect = lambda key: None
        db = self.store.pool.db
        db.execute("UPDATE chat_message SET tool_calls=NULL, content='[Error] old' WHERE id=3")
        db.commit()
        self.assertEqual(self.load()[1][-2].status, "error")

    def test_limit_applies_to_both_paths(self):
        self.store.limit = 2
        second = pair("second")
        self.store.save("s", 1, "", self.turn, second, [])
        self.store.pool.queries.clear()
        self.assertEqual(self.load()[1], second)
        self.assertEqual(len(self.store.pool.queries), 1)
        self.store.pool.db.execute("UPDATE chat_message SET status=0 WHERE id=3")
        self.store.pool.db.commit()
        self.assertEqual([m.id for m in self.load()[1]], ["2", "4"])
        self.store.redis.get.side_effect = ConnectionError()
        self.assertEqual([m.id for m in self.load()[1]], ["2", "4"])
