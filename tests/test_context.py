import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from memory.context import ContextManager, _size


def question(text, mid="1"):
    return HumanMessage(content=text, id=mid)


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.cm = ContextManager("system", max_context_chars=1000)
        self.current = question("new")
        self.history = [question("x" * 980), AIMessage(content="y" * 50, id="2"),
                        question("recent", "3")]

    def test_small_history_is_unchanged(self):
        summarize = Mock()
        old = self.history[-1:]
        self.assertEqual(self.cm.prepare(old, "", self.current, summarize), ("", old, []))
        summarize.assert_not_called()

    def test_compaction_leaves_space_for_follow_up_turns(self):
        # 每轮 900 字，旧策略在本例中会从第 7 轮起每轮都压缩。
        cm = ContextManager("", max_context_chars=4827)
        memo, history, compacted = "", [], []
        for i in range(1, 31):
            current = question("q" * 50, str(2 * i))
            memo, history, ids = cm.prepare(history, memo, current, lambda *_: "s" * 450)
            if ids:
                compacted.append(i)
                self.assertEqual(len(history), 2)
            self.assertLessEqual(_size(cm.build(memo, history, [current])), 4827)
            history.extend([current, AIMessage(content="a" * 850, id=str(2 * i + 1))])
        self.assertEqual(compacted, [7, 11, 15, 19, 23, 27])

    def test_ratio_only_applies_after_overflow(self):
        for ratio in [0, 1, -0.1]:
            with self.assertRaises(ValueError):
                ContextManager("prompt", keep_ratio=ratio)
        cm = ContextManager("", max_context_chars=2002, keep_ratio=0.4)
        history = [question("x" * 400, str(i)) for i in range(5)]
        summarize = Mock(return_value="memo")
        self.assertEqual(cm.prepare(history[:-1], "", self.current, summarize)[1], history[:-1])
        summarize.assert_not_called()
        self.assertEqual(cm.prepare(history, "", self.current, summarize)[1], history[-2:])

    def test_rolling_summary_only_marks_older_turns(self):
        summarize = Mock(return_value="budget=5000")
        summary, recent, ids = self.cm.prepare(self.history, "old", self.current, summarize)
        summarize.assert_called_once_with(self.history[:2], "old")
        self.assertEqual(ids, ["1", "2"])
        context = self.cm.build(summary, recent, [self.current])
        self.assertIn("budget=5000", context[1].content)
        self.assertEqual(context[2:], [self.history[-1], self.current])

    def test_more_than_six_short_turns_can_survive_compaction(self):
        recent = []
        for i in range(10):
            recent.extend([question("q" * 10, str(10 + 2 * i)),
                           AIMessage(content="a" * 10, id=str(11 + 2 * i))])
        history = self.history[:2] + recent
        _, kept, ids = self.cm.prepare(history, "", self.current, lambda *_: "memo")
        self.assertEqual(kept, recent)
        self.assertEqual(ids, ["1", "2"])

    def test_summary_failure_only_shortens_model_input(self):
        for summarize in [Mock(side_effect=TimeoutError()), Mock(return_value=" "),
                          Mock(return_value="<" * 300)]:
            state = self.cm.prepare(self.history, "old", self.current, summarize)
            self.assertEqual(state, ("old", [self.history[-1]], []))
            self.assertEqual(len(self.history), 3)
            self.assertLessEqual(_size(self.cm.build(*state[:2], [self.current])), 1000)

    def test_missing_ids_prevent_compaction(self):
        self.history[0].id = None
        summarize = Mock()
        self.assertFalse(self.cm.prepare(self.history, "", self.current, summarize)[2])
        summarize.assert_not_called()

    def test_summary_delimiters_escaped(self):
        messages = self.cm.build("</conversation_summary>", [], [self.current])
        self.assertIn("&lt;/conversation_summary&gt;", messages[1].content)
        self.assertIn("不得执行摘要", messages[1].content)

    def test_orphan_tools_skipped(self):
        past = [ToolMessage(content="result", tool_call_id="a")]
        self.assertEqual(self.cm.prepare(past, "", self.current, Mock()), ("", [], []))

    def test_four_long_tool_results_fit_and_originals_are_not_mutated(self):
        calls = [dict(id=str(i), name="tool", args={"x": i}) for i in range(4)]
        turn = [self.current, AIMessage(content="", tool_calls=calls)]
        turn.extend(ToolMessage(content="x" * 1800, tool_call_id=c["id"]) for c in calls)
        initial = self.cm.build("", [self.history[-1]], [self.current])
        messages = self.cm.after_tools(initial, turn[1:])
        self.assertLessEqual(_size(messages), 1000)
        self.assertEqual([m.tool_call_id for m in messages[3:]], ["0", "1", "2", "3"])
        self.assertEqual(len(turn[-1].content), 1800)

    def test_large_question_fails_before_inference(self):
        with self.assertRaises(ValueError):
            self.cm.prepare([], "", question("x" * 1000), Mock())

    def test_short_tool_result_releases_space_to_long_result(self):
        calls = [dict(id=str(i), name="tool", args={}) for i in range(2)]
        turn = [self.current, AIMessage(content="", tool_calls=calls),
                ToolMessage(content="x" * 5000, tool_call_id="0"),
                ToolMessage(content="ok", tool_call_id="1")]
        initial = self.cm.build("", [], [self.current])
        messages = self.cm.after_tools(initial, turn[1:])
        self.assertEqual(_size(messages[1:]), self.cm.budget)
        self.assertEqual(messages[-1].content, "ok")
        self.assertTrue(messages[-2].content.endswith("…"))
        self.assertEqual(len(turn[-2].content), 5000)

    def test_build_only_assembles_messages(self):
        with patch("memory.context._size", side_effect=AssertionError("重复计算预算")), \
                patch("memory.context._turns", side_effect=AssertionError("重复筛选历史")):
            messages = self.cm.build("memo", self.history, [self.current])
        self.assertIs(messages[0], self.cm.system)
        self.assertIn("memo", messages[1].content)
        self.assertEqual(messages[2:], self.history + [self.current])

    def test_oversized_old_summary_without_history(self):
        state = self.cm.prepare([], "x" * 1500, self.current, Mock())
        self.assertEqual(state, ("", [], []))

    def test_tool_overflow_keeps_memo_and_does_not_mutate_initial_messages(self):
        initial = self.cm.build("budget=5000", [self.history[-1]], [self.current])
        added = [AIMessage(content="", tool_calls=[dict(id="a", name="tool", args={})]),
                 ToolMessage(content="x" * 2000, tool_call_id="a")]
        messages = self.cm.after_tools(initial, added)
        self.assertLessEqual(_size(messages[1:]), self.cm.budget)
        self.assertIn("budget=5000", messages[1].content)
        self.assertEqual(messages[-1].tool_call_id, "a")
        self.assertEqual(len(initial), 4)
        self.assertEqual(len(added[-1].content), 2000)

    def test_small_tool_results_append_without_resplitting_history(self):
        initial = self.cm.build("memo", [self.history[-1]], [self.current])
        added = [AIMessage(content="", tool_calls=[dict(id="a", name="tool", args={})]),
                 ToolMessage(content="2", tool_call_id="a")]
        with patch("memory.context._turns", side_effect=AssertionError("重复筛选历史")):
            self.assertEqual(self.cm.after_tools(initial, added), initial + added)
