"""走真实接口、工具和存储代码，只替换外部服务。"""

import threading
import time
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import agent, app
from llm import LLMError
from tests.test_storage import make_store
from tools.calculator import calculate
from tools.manager import ToolManager
from tools.web_search import web_search
from utils.lock import session_lock


def call(name="calculate", **args):
    return dict(id="t", name=name, args=args)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.store = make_store()
        self.addCleanup(self.store.pool.db.close)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.model = Mock()
        for name, target, value in [
            ("store", agent, self.store),
            ("model", agent.llm, self.model),
        ]:
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def post(self, user=1, question="1+1"):
        return self.client.post("/app_start", json={
            "user_id": user, "session_id": "s", "question": question,
        })

    def assert_status(self, result, code, status):
        self.assertEqual(result.status_code, code)
        self.assertEqual(result.json()["status"], status)
        self.assertTrue(result.json()["response"])
        UUID(result.json()["request_id"])

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_summary_includes_tool_arguments_and_failure(self):
        history = [
            AIMessage(content="", tool_calls=[call(expression="1/0")]),
            ToolMessage(content="[Error] failed", status="error", tool_call_id="t"),
        ]
        with patch.object(agent.llm, "plain") as plain:
            plain.invoke.return_value = AIMessage(content="memo")
            agent.llm.summarize(history, "")
        transcript = plain.invoke.call_args.args[0][-1].content
        self.assertIn("1/0", transcript)
        self.assertIn("tool t (error): [Error] failed", transcript)

    def test_blank_inputs_rejected_before_loading_history(self):
        for field in ("question", "session_id"):
            with self.subTest(field=field):
                data = {"session_id": "s", "question": "hello", "user_id": 1}
                data[field] = " \t\n　"
                response = self.client.post("/app_start", json=data)
                self.assert_status(response, 422, "invalid_input")
                self.assertEqual(response.json()["detail"][0]["loc"][-1], field)
        self.model.invoke.assert_not_called()
        self.assertEqual(self.store.pool.queries, [])

    def test_tool_then_follow_up(self):
        tool_call = call(expression="1+1")
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call]),
            AIMessage(content="2"),
            AIMessage(content="previous result was 2"),
        ]
        response = self.post().json()
        self.assertEqual(response["response"], "2")
        UUID(response["request_id"])
        self.assertEqual(self.model.invoke.call_args.args[0][-1].content, "1+1 = 2")
        self.post(question="repeat")
        history = self.model.invoke.call_args.args[0]
        self.assertEqual([m.type for m in history], ["system", "human", "ai", "tool", "ai", "human"])
        self.assertEqual(history[3].tool_call_id, "t")

    def test_content_blocks_normalized(self):
        self.model.invoke.return_value = AIMessage(content=[{"type": "text", "text": "OK"}])
        result = self.post()
        self.assert_status(result, 200, "ok")
        self.assertEqual(result.json()["response"], "OK")

    def test_session_owner_check_before_model(self):
        self.model.invoke.return_value = AIMessage(content="private")
        self.post()
        self.assert_status(self.post(user=2), 403, "forbidden")
        self.assertEqual(self.model.invoke.call_count, 1)

    def test_too_long_question_does_not_invoke_model(self):
        response = self.post(question="x" * 6500)
        self.assert_status(response, 413, "context_too_long")
        self.assertIn("过长", response.json()["response"])
        self.model.invoke.assert_not_called()

    def test_invalid_response_is_not_persisted(self):
        self.model.invoke.return_value = AIMessage(content="")
        result = self.post()
        self.assert_status(result, 502, "model_error")
        self.assertIn("有效回答", result.json()["response"])
        self.assertEqual(self.store.load("s", 1), ("", []))

    def test_missing_call_id_gets_generated(self):
        tool = dict(call(expression="1+1"), id=None)
        self.model.invoke.side_effect = [AIMessage(content="", tool_calls=[tool]),
                                         AIMessage(content="2")]
        self.post()
        messages = self.model.invoke.call_args.args[0]
        UUID(messages[-1].tool_call_id)
        self.assertEqual(messages[-2].tool_calls[0]["id"], messages[-1].tool_call_id)

    def test_duplicate_ids_are_disambiguated_and_initial_input_built_once(self):
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[call(expression="1+1"), call(expression="3+4")]),
            AIMessage(content="done"),
        ]
        with patch.object(agent.context, "build", wraps=agent.context.build) as build:
            self.assert_status(self.post(), 200, "ok")
            build.assert_called_once()
        history = self.store.load("s", 1)[1]
        ids = [c["id"] for c in history[1].tool_calls]
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(ids, [m.tool_call_id for m in history[2:4]])

    def test_failed_summary_preserves_history_in_cache_and_database(self):
        self.model.invoke.side_effect = [AIMessage(content="x" * 5100), AIMessage(content="done")]
        self.post(question="first")
        with patch.object(agent.llm, "plain") as plain:
            plain.invoke.return_value = AIMessage(content="too long" * 1000)
            self.assert_status(self.post(question="second"), 200, "ok")
        self.assertEqual([m.type for m in self.model.invoke.call_args.args[0]], ["system", "human"])
        for source in ("cache", "database"):
            with self.subTest(source=source):
                summary, messages = self.store.load("s", 1)
                self.assertEqual(summary, "")
                self.assertEqual([m.content for m in messages if m.type == "human"], ["first", "second"])
                self.store.redis.get.side_effect = lambda key: None

    def test_summary_batches_long_transcript(self):
        with patch.object(agent.llm, "plain") as plain:
            plain.invoke.side_effect = [AIMessage(content="part"), AIMessage(content="final")]
            result = agent.llm.summarize([AIMessage(content="x" * 7000)], "")
            self.assertEqual(result, "final")
            self.assertIn("part", plain.invoke.call_args.args[0][-1].content)

    @patch("llm.time.sleep")
    def test_transient_retry(self, sleep):
        self.model.invoke.side_effect = [ConnectionError(), AIMessage(content="ok")]
        self.assertEqual(self.post().json()["response"], "ok")
        sleep.assert_called_once_with(1)

    @patch("llm.time.sleep")
    def test_retry_limit(self, sleep):
        self.model.invoke.side_effect = TimeoutError()
        with self.assertRaises(LLMError):
            agent.llm.chat([])
        self.assertEqual(self.model.invoke.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    @patch("llm.time.sleep")
    def test_model_timeouts_are_not_reported_as_answers(self, sleep):
        self.model.invoke.side_effect = TimeoutError()
        self.assert_status(self.post(), 504, "timeout")

    def test_model_error_does_not_store_partial_turn(self):
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[call(expression="2*3")]), ValueError("private"),
        ]
        response = self.post().json()["response"]
        self.assertNotIn("private", response)
        self.assertEqual(self.model.invoke.call_count, 2)
        self.assertEqual(self.store.load("s", 1), ("", []))

    def test_failed_tool_does_not_block_next_call(self):
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[call("missing"), dict(call(expression="2*3"), id="b")]),
            AIMessage(content="6"),
        ]
        self.post()
        results = self.model.invoke.call_args.args[0][-2:]
        self.assertEqual([r.status for r in results], ["error", "success"])
        self.assertEqual([r.tool_call_id for r in results], ["t", "b"])

    def test_tenth_tool_step_gets_one_plain_answer(self):
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[dict(call(expression=f"{i}+1"), id=str(i))])
            for i in range(10)
        ]
        with patch.object(agent.llm, "plain") as plain:
            plain.invoke.return_value = AIMessage(content="最后一次计算结果是 10")
            response = self.post()
            self.assert_status(response, 200, "ok")
            self.assertEqual(self.model.invoke.call_count, 10)
            plain.invoke.assert_called_once()
            messages = plain.invoke.call_args.args[0]
            self.assertIn("只能直接回答", messages[0].content)
            self.assertEqual(messages[-1].content, "9+1 = 10")
        history = self.store.load("s", 1)[1]
        self.assertEqual(history[-1].content, response.json()["response"])
        self.assertEqual(history[-2].tool_call_id, "9")

    def test_final_pass_never_executes_more_tools(self):
        self.model.invoke.return_value = AIMessage(content="", tool_calls=[call(expression="1+1")])
        with patch.object(agent, "max_steps", 1), patch.object(agent.llm, "plain") as plain, \
                patch.object(agent.tools, "execute", wraps=agent.tools.execute) as execute:
            plain.invoke.return_value = AIMessage(content="", tool_calls=[call(expression="2+2")])
            self.assert_status(self.post(), 422, "step_limit")
            plain.invoke.assert_called_once()
            execute.assert_called_once()
        self.assertEqual(self.store.load("s", 1), ("", []))

    def test_final_answer_on_last_step_is_accepted(self):
        self.model.invoke.return_value = AIMessage(content="done")
        with patch.object(agent, "max_steps", 1), patch.object(agent.llm, "plain") as plain:
            self.assertEqual(self.post().json()["response"], "done")
            plain.invoke.assert_not_called()

    def test_final_pass_failure_does_not_retry_or_save_half_a_turn(self):
        self.model.invoke.return_value = AIMessage(content="", tool_calls=[call(expression="3+4")])
        with patch.object(agent, "max_steps", 1), patch.object(agent.llm, "plain") as plain:
            plain.invoke.side_effect = TimeoutError()
            self.assert_status(self.post(), 504, "timeout")
            plain.invoke.assert_called_once()
        self.assertEqual(self.store.load("s", 1), ("", []))

    def test_more_than_eight_tool_calls_in_one_batch_and_across_steps(self):
        calls = [dict(call(expression=f"{i}*2"), id=str(i)) for i in range(11)]
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=calls[:9]),
            AIMessage(content="", tool_calls=calls[9:]),
            AIMessage(content="done"),
        ]
        self.assert_status(self.post(), 200, "ok")
        history = self.store.load("s", 1)[1]
        results = [m for m in history if m.type == "tool"]
        self.assertEqual([m.tool_call_id for m in results], [str(i) for i in range(11)])
        self.assertEqual(results[-1].content, "10*2 = 20")

    def test_long_observation_preserved_when_it_fits(self):
        self.model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[call("web_search", query="test")]),
            AIMessage(content="done"),
        ]
        with patch.object(agent.tools, "_invoke", return_value="x" * 3200):
            self.assert_status(self.post(), 200, "ok")
        self.assertEqual(len(self.model.invoke.call_args.args[0][-1].content), 3200)
        self.assertEqual(len(self.store.load("s", 1)[1][-2].content), 3200)

    def test_deadline_includes_session_queue(self):
        with session_lock("s"), patch.object(agent, "timeout", 0.05):
            self.assert_status(self.post(), 504, "timeout")
        self.model.invoke.assert_not_called()
        self.assertEqual(self.store.pool.queries, [])

    @patch("llm.time.sleep")
    def test_no_retry_when_backoff_exceeds_time_left(self, sleep):
        self.model.invoke.side_effect = ConnectionError()
        with patch.object(agent, "timeout", 0.5):
            self.assert_status(self.post(), 504, "timeout")
        sleep.assert_not_called()
        self.assertEqual(self.model.invoke.call_count, 1)

    def test_slow_model_cannot_start_tools_or_save_after_timeout(self):
        release = threading.Event()

        def slow_reply(messages):
            release.wait(3)
            return AIMessage(content="", tool_calls=[call(expression="1+1")])

        self.model.invoke.side_effect = slow_reply
        with patch.object(agent, "timeout", 0.1), patch.object(agent.tools, "execute") as execute:
            try:
                start = time.monotonic()
                self.assert_status(self.post(), 504, "timeout")
                self.assertLess(time.monotonic() - start, 1.5)
            finally:
                release.set()
            # 等慢模型真正退出后，再检查没有迟到的写入。
            with session_lock("s"):
                self.assertEqual(self.store.load("s", 1), ("", []))
            execute.assert_not_called()

    def test_slow_summary_cannot_start_next_chunk_or_chat(self):
        release = threading.Event()
        self.store.load = Mock(return_value=("", [
            HumanMessage(content="old", id="1"), AIMessage(content="x" * 7000, id="2")
        ]))

        def slow_summary(messages):
            release.wait(3)
            return AIMessage(content="summary")

        with patch.object(agent.llm, "plain") as plain, patch.object(agent, "timeout", 0.1):
            plain.invoke.side_effect = slow_summary
            try:
                self.assert_status(self.post(), 504, "timeout")
            finally:
                release.set()
            with session_lock("s"):
                plain.invoke.assert_called_once()
                self.model.invoke.assert_not_called()
                self.assertEqual(self.store.pool.queries, [])

    def test_expired_tool_batch_stops_before_second_tool(self):
        release = threading.Event()
        slow = Mock()
        slow.name = "slow"
        slow.invoke.side_effect = lambda _: release.wait(3)
        self.model.invoke.return_value = AIMessage(
            content="", tool_calls=[call("slow"), dict(call("slow"), id="t2")]
        )
        with patch.object(agent, "timeout", 0.1), patch.object(agent, "tools", ToolManager([slow])):
            try:
                self.assert_status(self.post(), 504, "timeout")
            finally:
                release.set()
            with session_lock("s"):
                slow.invoke.assert_called_once()
                self.assertEqual(self.store.load("s", 1), ("", []))

    def test_storage_failure_does_not_leak_exception(self):
        with patch.object(self.store, "load", side_effect=RuntimeError("private")):
            result = self.post()
        self.assert_status(result, 500, "service_error")
        self.assertNotIn("private", result.text)

    def test_compaction_updates_summary_and_retains_latest_question(self):
        self.model.invoke.side_effect = [AIMessage(content="x" * 2600),
                                         AIMessage(content="y" * 2600), AIMessage(content="done")]
        with patch.object(agent.llm, "plain") as plain:
            plain.invoke.return_value = AIMessage(content="summary")
            self.post(question="first")
            self.post(question="second")
            self.post(question="third")
            plain.invoke.assert_called_once()
        self.assertIn("summary", self.model.invoke.call_args.args[0][1].content)
        summary, messages = self.store.load("s", 1)
        self.assertEqual(summary, "summary")
        self.assertEqual([m.content for m in messages if m.type == "human"], ["second", "third"])


class ToolTests(unittest.TestCase):
    def test_lock_lifetime(self):
        with session_lock("s") as _:
            self.assertTrue(session_lock("s").locked())
            self.assertFalse(session_lock("different").locked())
        self.assertFalse(session_lock("s").locked())

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            ToolManager([calculate, calculate])

    def test_validation_and_business_errors(self):
        tools = ToolManager([calculate])
        for args in [{}, {"expression": "1/0"}]:
            result = tools.execute(call(**args))
            self.assertEqual(result.status, "error")
            self.assertEqual(result.tool_call_id, "t")

    def test_timeout_holds_slot_until_worker_exits(self):
        release = threading.Event()
        slow = Mock()
        slow.name = "slow"
        slow.invoke.side_effect = lambda _: release.wait(2)
        tools = ToolManager([slow], timeout_seconds=0.02, max_workers=1)
        try:
            self.assertIn("超时", tools.execute(call("slow")).content)
            self.assertIn("繁忙", tools.execute(call("slow")).content)
        finally:
            release.set()
        self.assertTrue(tools.slots.acquire(timeout=1))
        tools.slots.release()

    def test_exceptions_and_empty_results(self):
        fake = Mock()
        fake.name = "tool"
        fake.invoke.side_effect = [RuntimeError("detail"), None, "", "   ", "x" * 100]
        tools = ToolManager([fake])
        for _ in range(4):
            self.assertEqual(tools.execute(call("tool")).status, "error")
        self.assertEqual(tools.execute(call("tool")).content, "x" * 100)

    def test_http_timeout(self):
        from urllib.error import URLError
        with patch("tools.web_search.urllib.request.urlopen", side_effect=URLError(TimeoutError())):
            result = ToolManager([web_search]).execute(call("web_search", query="test"))
        self.assertIn("超时", result.content)
