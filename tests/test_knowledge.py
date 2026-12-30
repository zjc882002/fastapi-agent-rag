"""临时知识库和内存会话库，不读写个人文档或真实聊天记录。"""

import asyncio
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk

from app import agent, app
from rag.vector_store import VectorStore
from rag.rag_service import make_search_tool
from tests.test_storage import make_store
from utils.lock import session_lock


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # 只替换 Ollama。切分、向量持久化、过滤、排序和阈值都运行真实代码。
        self.embedding = Mock()
        self.embedding.embed_documents.side_effect = lambda texts: [[1., 0.] for _ in texts]
        self.embedding.embed_query.return_value = [1., 0.]
        self.kb = VectorStore(Path(folder.name) / "chroma", embeddings=self.embedding)
        self.addCleanup(lambda: self.kb.client.close())
        self.store = make_store()
        self.addCleanup(self.store.pool.db.close)
        self.model = Mock()
        self.enterContext(patch("app.vector_store", self.kb))
        self.enterContext(patch.dict(agent.tools.tools, search_knowledge=make_search_tool(self.kb)))
        self.enterContext(patch.object(agent, "store", self.store))
        self.enterContext(patch.object(agent.llm, "model", self.model))
        self.client = self.enterContext(TestClient(app))
        self.body = dict(user_id=1, session_id="s", question="班车在哪里集合？")

    def upload(self, text, name="通知.md", user=1):
        return self.client.post("/documents", data={"user_id": user},
                                files={"file": (name, text)})

    def test_md5_skips_splitting_even_after_restart_or_rename(self):
        raw = ("前" * 400 + "\n\n" + "后" * 250).encode()
        first = self.upload(raw).json()
        self.assertFalse(first["duplicate"])
        self.assertEqual(first["parts"], 2)
        self.kb.client.close()
        self.kb = VectorStore(self.kb.path, embeddings=self.embedding)
        self.enterContext(patch("app.vector_store", self.kb))
        with patch.object(self.kb.splitter, "create_documents", side_effect=AssertionError("重复切分")):
            again = self.kb.add_document(1, "other.txt", raw)
        self.embedding.embed_documents.assert_called_once_with(["前" * 400, "后" * 250])
        self.assertEqual(len(self.kb.search(1, "班车")), 2)
        self.assertTrue(again["duplicate"])
        self.assertEqual(again["md5"], first["md5"])
        self.assertFalse(self.upload(raw, user=2).json()["duplicate"])
        self.assertFalse(self.upload(b"changed").json()["duplicate"])
        self.assertEqual(len(self.kb.documents(1)), 2)

    def test_concurrent_upload_indexes_once(self):
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: self.kb.add_document(1, "test.md", b"hello"), range(2)))
        self.assertEqual(sum(item["duplicate"] for item in results), 1)
        self.embedding.embed_documents.assert_called_once()
        self.assertEqual(len(self.kb.search(1, "hello")), 1)

    def test_retriever_ranking_threshold_and_user_filter(self):
        self.embedding.embed_documents.side_effect = [
            [[0., 1.]], [[0.8, 0.6]], [[1., 0.]], [[1., 0.]]]
        for name in ("a", "b", "c"):
            self.upload(name.encode(), name + ".md")
        self.upload(b"other", user=2)
        hits = self.kb.search(1, "topic")
        self.assertEqual([item.metadata["source"] for item in hits], ["c.md", "b.md"])
        self.kb.top_k = 1
        self.assertEqual(len(self.kb.search(1, "topic")), 1)
        self.assertEqual(self.kb.search(2, "topic")[0].page_content, "other")
        self.embedding.embed_query.return_value = [0., -1.]
        self.assertEqual(self.kb.search(2, "topic"), [])

    def test_embedding_failure_cleans_up_batches_and_allows_retry(self):
        self.embedding.embed_documents.side_effect = [[[1., 0.]] * 32, ConnectionError()]
        raw = b"abc" * 5200
        self.assertEqual(self.upload(raw).status_code, 503)
        self.assertEqual(self.kb.documents(1), [])
        self.assertEqual(self.kb.search(1, "topic"), [])
        self.embedding.embed_query.assert_not_called()
        self.embedding.embed_documents.side_effect = lambda texts: [[1., 0.] for _ in texts]
        self.assertFalse(self.upload(raw).json()["duplicate"])

    def search_call(self):
        return dict(name="search_knowledge", args={"query": "班车"}, id="rag")

    def test_normal_chat_skips_retrieval(self):
        self.upload(b"info")
        self.model.invoke.return_value = AIMessage(content="你好")
        self.client.post("/app_start", json={**self.body, "question": "你好"})
        self.embedding.embed_query.assert_not_called()

    def test_tool_cannot_override_user(self):
        self.upload(b"private", user=2)
        call = self.search_call()
        call["args"]["user_id"] = 2
        result = agent.tools.execute(call, user_id=1)
        self.assertNotIn("private", result.content)
        self.assertEqual(result.artifact, [])

    def test_retrieval_error_is_reported_in_both_chat_modes(self):
        self.upload(b"info")
        self.embedding.embed_query.side_effect = ConnectionError("private")
        self.model.invoke.return_value = AIMessage(content="", tool_calls=[self.search_call()])
        self.model.stream.return_value = [AIMessageChunk(content="", tool_calls=[self.search_call()])]
        response = self.client.post("/app_start", json=self.body)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "retrieval_error")
        self.assertEqual(self.events()[-1][1]["status"], "retrieval_error")
        self.assertEqual(self.store.load("s", 1), ("", []))

    def test_invalid_document_rolls_back(self):
        for data in [b"  ", b"\xff", b"a\0b"]:
            self.assertEqual(self.upload(data).status_code, 422)
        self.assertEqual(self.upload(b"binary", "bad.pdf").status_code, 422)
        self.assertEqual(self.kb.documents(1), [])

    def test_document_search_and_delete_are_user_scoped(self):
        item = self.upload("班车在南门集合。Shuttle schedule".encode()).json()
        self.assertEqual(self.kb.search(2, "班车"), [])
        self.assertEqual(self.kb.search(1, "SHUTTLE")[0].metadata["source"], "通知.md")
        self.assertEqual(self.kb.search(1, "???"), [])
        params = dict(user_id=2, md5=item["md5"])
        self.client.delete("/documents", params=params)
        self.assertTrue(self.kb.search(1, "班车"))
        self.client.delete("/documents", params={**params, "user_id": 1})
        self.assertEqual(self.kb.search(1, "班车"), [])
        self.assertEqual(self.client.get("/documents?user_id=1").json(), [])

    def test_rag_across_sessions_and_raw_question_storage(self):
        self.upload("班车在南门集合。".encode())

        for session in ("first", "second"):
            self.model.invoke.side_effect = [
                AIMessage(content="", tool_calls=[self.search_call()]),
                AIMessage(content="南门" if session == "first" else "南门 [通知.md#1]"),
            ]
            result = self.client.post("/app_start", json={**self.body, "session_id": session})
            self.assertEqual(result.json()["response"].count("[通知.md#1]"), 1)
            prompt = self.model.invoke.call_args.args[0][-1].content
            self.assertNotIn("班车在南门", self.store.load(session, 1)[1][2].content)
            self.assertIn("南门", prompt)
            self.assertIn("通知.md", prompt)
            self.assertEqual(self.store.load(session, 1)[1][0].content, self.body["question"])

    def events(self):
        response = self.client.post("/app_start/stream", json=self.body)
        self.assertIn("text/event-stream", response.headers["content-type"])
        return [(e.splitlines()[0][7:], json.loads(e.splitlines()[1][6:]))
                for e in response.text.strip().split("\n\n")]

    def test_stream_sends_text_before_completion(self):
        release = threading.Event()

        def delayed(*args):
            yield AIMessageChunk(content="first")
            if not release.wait(3):
                raise AssertionError("客户端未及时收到第一段")
            yield AIMessageChunk(content="second")

        async def read():
            stream = agent.stream(**self.body, request_id="live")
            try:
                self.assertEqual(await anext(stream), ("delta", "first"))
                release.set()
                return [part async for part in stream]
            finally:
                release.set()
                await stream.aclose()

        self.model.stream.side_effect = delayed
        self.assertEqual(asyncio.run(read()), [("delta", "second"), ("done", "firstsecond")])

    def test_stream_with_rag_tool(self):
        self.upload("班车在南门集合。".encode())
        self.model.stream.side_effect = [
            [AIMessageChunk(content="", tool_calls=[
                self.search_call(), dict(name="calculate", args={"expression": "2+3"}, id="c")])],
            [AIMessageChunk(content="答\n"), AIMessageChunk(content="5")],
        ]
        events = self.events()
        self.assertEqual([name for name, _ in events], ["delta", "delta", "delta", "done"])
        answer = "答\n5\n\n本轮检索片段 [通知.md#1]"
        self.assertEqual(events[-1][1]["response"], answer)
        self.assertEqual("".join(d["response"] for _, d in events[:-1]), answer)
        self.assertEqual(len({d["request_id"] for _, d in events}), 1)
        messages = self.model.stream.call_args.args[0]
        self.assertIn("班车在南门", messages[-2].content)
        self.assertEqual(messages[-1].content, "2+3 = 5")
        self.assertEqual(self.store.load("s", 1)[1][-1].content, answer)

    def test_closing_stream_during_generation_skips_save(self):
        release = threading.Event()

        def delayed(*args):
            yield AIMessageChunk(content="半句")
            release.wait(3)
            yield AIMessageChunk(content="后半句")

        async def stop():
            stream = agent.stream(**self.body, request_id="stop")
            self.assertEqual(await anext(stream), ("delta", "半句"))
            await stream.aclose()
            release.set()

        self.model.stream.side_effect = delayed
        asyncio.run(stop())
        with session_lock("s"):
            self.assertEqual(self.store.load("s", 1), ("", []))

    def test_stream_error_does_not_repeat_or_save_partial_answer(self):
        def broken(*args):
            yield AIMessageChunk(content="半句")
            raise ConnectionError("private")

        self.model.stream.side_effect = broken
        events = self.events()
        self.assertEqual([name for name, _ in events], ["delta", "error"])
        self.assertEqual(events[-1][1]["status"], "model_error")
        self.assertNotIn("private", str(events))
        self.model.stream.assert_called_once()
        self.assertEqual(self.store.load("s", 1), ("", []))
