"""MySQL 保存完整轮次。Redis 只缓存最近一次提交后的摘要和原文窗口。"""

import json
import logging
from contextlib import contextmanager

import pymysql
import redis
from dbutils.pooled_db import PooledDB
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from utils.deadline import Deadline

logger = logging.getLogger(__name__)
ROLES = {"human": 1, "ai": 2, "tool": 4}
VISIBLE = "status=1 AND summarized=0 AND role IN (1,2,4)"


def _row(message):
    """沿用原表字段。助手行的 JSON 存调用列表，工具行存执行状态。"""
    metadata = getattr(message, "tool_calls", None)
    content = message.content
    if message.type == "tool":
        metadata = {"status": message.status}
        # 模型读取片段正文，MySQL 和 Redis 只保存出处。
        if message.name == "search_knowledge" and message.artifact:
            content = "已检索 " + " ".join(message.artifact)
    return (ROLES[message.type], content,
            json.dumps(metadata, ensure_ascii=False) if metadata else None,
            getattr(message, "tool_call_id", None))


def _message(row):
    mid, role, text, metadata, call_id = row
    fields = {"id": str(mid), "content": text or ""}
    if role == 1:
        return HumanMessage(**fields)
    if role == 2:
        return AIMessage(**fields, tool_calls=json.loads(metadata) if metadata else [])
    if role == 4:
        # 旧记录没有状态字段，按旧版工具错误前缀还原。
        status = "error" if fields["content"].startswith("[Error]") else "success"
        if metadata:
            data = json.loads(metadata)
            if isinstance(data, dict):
                status = data.get("status", status)
        return ToolMessage(**fields, tool_call_id=call_id, status=status)
    raise ValueError("未知的历史消息类型")


class ChatStore:
    def __init__(self, config):
        # config 是完整的 YAML 配置。self.pool 复用 MySQL 连接，供会话读写使用。
        self.pool = PooledDB(
            pymysql,            # 连接 MySQL 的数据库驱动
            maxconnections=20,  # 连接池最多同时打开的连接数
            maxcached=5,        # 最多保留的空闲连接数
            blocking=True,      # 连接用完时等待其他请求归还连接
            **config["mysql"],  # 将主机、端口等配置展开为连接参数
        )
        self.redis = redis.Redis(**config["redis"])  # Redis 客户端，读写会话快照
        self.limit = config["message"]["limit"]      # 每个会话最多读取和缓存的消息条数
        self.ttl = config["message"]["ttl"]          # Redis 快照的有效期，单位为秒
        if self.limit < 1 or self.ttl < 1:
            raise ValueError("消息窗口和缓存有效期必须为正数")

    @contextmanager
    def _cursor(self):
        # 同一轮的摘要、旧消息标记和新消息共享一次事务。
        conn = self.pool.connection()
        try:
            conn.begin()
            with conn.cursor() as cur:
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _cache(self, key, summary, messages, visible_count):
        try:
            rows = [(m.id, *_row(m)) for m in messages[-self.limit:]]
            payload = [summary, rows, visible_count]
            self.redis.setex(key, self.ttl, json.dumps(payload, ensure_ascii=False))
        except Exception as exc:
            logger.warning("Redis 写入失败 %s，下次按 MySQL 版本回源", type(exc).__name__)

    def load(self, session_id, user_id):
        key = f"chat:v3:{user_id}:{session_id}"
        with self._cursor() as cur:
            # 旧摘要表只有 session_id，所以每个会话只允许一个用户。
            # 停用历史消息时最大 id 不会变化，还要核对可见消息数。
            cur.execute(
                "SELECT MIN(user_id), MAX(user_id), MAX(id), "
                f"COUNT(CASE WHEN {VISIBLE} THEN 1 END) FROM chat_message "
                "WHERE session_id=%s", (session_id,),
            )
            first, last, version, visible_count = cur.fetchone()
            if version is None:
                return "", []
            if first != user_id or last != user_id:
                raise PermissionError("会话归属不匹配")

            try:
                raw = self.redis.get(key)
                if raw:
                    summary, rows, cached_count = json.loads(raw)
                    if (isinstance(summary, str) and rows and cached_count == visible_count
                            and int(rows[-1][0]) == version):
                        return summary, [_message(r) for r in rows[-self.limit:]]
            except Exception as exc:
                logger.warning("Redis 缓存不可用 %s，回源 MySQL", type(exc).__name__)

            cur.execute("SELECT summary FROM chat_summary WHERE session_id=%s", (session_id,))
            record = cur.fetchone()
            summary = (record[0] if record else "") or ""
            cur.execute(
                "SELECT id, role, content, tool_calls, tool_call_id FROM chat_message "
                f"WHERE session_id=%s AND user_id=%s AND {VISIBLE} ORDER BY id DESC LIMIT %s",
                (session_id, user_id, self.limit),
            )
            messages = [_message(row) for row in reversed(cur.fetchall())]
        self._cache(key, summary, messages, visible_count)
        return summary, messages

    def save(self, session_id, user_id, summary, history, turn, summarized_ids, deadline=None):
        deadline = deadline or Deadline()
        # 不在模型推理或工具调用期间占用数据库连接。
        with self._cursor() as cur:
            deadline.remaining()
            if summarized_ids:
                cur.execute(
                    "INSERT INTO chat_summary(session_id, summary) VALUES(%s, %s) "
                    "ON DUPLICATE KEY UPDATE summary=VALUES(summary)",
                    (session_id, summary),
                )
                cur.execute(
                    "UPDATE chat_message SET summarized=1 "
                    "WHERE session_id=%s AND user_id=%s AND id IN %s",
                    (session_id, user_id, tuple(map(int, summarized_ids))),
                )
            for message in turn:
                cur.execute(
                    "INSERT INTO chat_message(session_id,user_id,role,content,tool_calls,tool_call_id) "
                    "VALUES(%s,%s,%s,%s,%s,%s)", (session_id, user_id, *_row(message)),
                )
                message.id = str(cur.lastrowid)
            cur.execute(
                f"SELECT COUNT(*) FROM chat_message WHERE session_id=%s AND {VISIBLE}",
                (session_id,),
            )
            visible_count = cur.fetchone()[0]
            # 提交前若已超时，抛出异常让 _cursor 回滚整轮。
            deadline.remaining()

        # 整份覆盖；即使上一轮 Redis 写入失败，也不会创建只有一条回答的列表。
        self._cache(f"chat:v3:{user_id}:{session_id}", summary, history + turn, visible_count)
