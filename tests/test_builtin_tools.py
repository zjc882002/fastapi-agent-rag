import unittest
from unittest.mock import patch

from tools.manager import ToolManager
from tools.calculator import calculate
from tools.current_time import current_time
from tools.bmi import calculate_bmi
from tools.web_search import web_search
import tools.web_search as web_search_module


RSS_FIXTURE = """<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel><title>t</title>
  <item>
    <title>LangChain 官方文档</title>
    <link>https://python.langchain.com/</link>
    <description>Build &lt;b&gt;agents&lt;/b&gt; with tools.</description>
  </item>
  <item>
    <title>第二篇</title>
    <link>https://example.com/b</link>
    <description>  多余   空白  </description>
  </item>
</channel></rss>
"""


EMPTY_RSS = """<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel><title>t</title></channel></rss>
"""


class CalculatorTests(unittest.TestCase):
    def test_basic_arithmetic_returns_expression_and_result(self):
        self.assertEqual(
            calculate.invoke({"expression": "(23*47+18)/6"}),
            "(23*47+18)/6 = 183.1666667",
        )

    def test_power_and_unary_minus(self):
        self.assertEqual(calculate.invoke({"expression": "-2**10"}), "-2**10 = -1024")

    def test_division_by_zero_is_business_error(self):
        with self.assertRaises(ValueError):
            calculate.invoke({"expression": "1/0"})

    def test_function_call_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate.invoke({"expression": "__import__('os').system('dir')"})

    def test_huge_exponent_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate.invoke({"expression": "9**999"})

    def test_empty_expression_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate.invoke({"expression": "   "})

    def test_invalid_intermediate_values_are_rejected(self):
        for expression in ("1e999**0", "0**-1", "((2**64)**64)**64"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate.invoke({"expression": expression})

    def test_bmi_rejects_nonfinite_input(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                calculate_bmi.invoke({"height_cm": 170, "weight_kg": value})


class CurrentTimeTests(unittest.TestCase):
    def test_default_is_utc_plus_8(self):
        text = current_time.invoke({})

        self.assertIn("UTC+8", text)
        self.assertIn("星期", text)
        self.assertIn("ISO 8601", text)

    def test_zero_offset(self):
        self.assertIn("UTC+0", current_time.invoke({"utc_offset_hours": 0}))

    def test_out_of_range_offset_is_rejected(self):
        with self.assertRaises(ValueError):
            current_time.invoke({"utc_offset_hours": 30})


class WebSearchTests(unittest.TestCase):
    def test_formats_titles_links_and_snippets(self):
        with patch.object(web_search_module, "_fetch", return_value=RSS_FIXTURE):
            text = web_search.invoke({"query": "langchain"})

        self.assertIn("1. LangChain 官方文档", text)
        self.assertIn("https://python.langchain.com/", text)
        # HTML 标签被清掉，实体被还原。
        self.assertIn("Build agents with tools.", text)
        self.assertIn("2. 第二篇", text)
        self.assertIn("多余 空白", text)

    def test_empty_search_is_not_treated_as_failure(self):
        with patch.object(web_search_module, "_fetch", return_value=EMPTY_RSS):
            text = web_search.invoke({"query": "no-such-result-xyz"})

        self.assertIn("没有找到", text)

    def test_max_results_is_capped(self):
        with patch.object(web_search_module, "_fetch", return_value=RSS_FIXTURE) as fetch:
            web_search.invoke({"query": "q", "max_results": 99})

        self.assertIn(f"count={web_search_module.MAX_RESULTS_LIMIT}", fetch.call_args[0][0])

    def test_blank_query_is_business_error(self):
        with self.assertRaises(ValueError):
            web_search.invoke({"query": "  "})

    def test_network_error_propagates_as_transient(self):
        with patch.object(
            web_search_module,
            "_fetch",
            side_effect=ConnectionError("timeout"),
        ):
            with self.assertRaises(ConnectionError):
                web_search.invoke({"query": "langchain"})


class RegistryIntegrationTests(unittest.TestCase):
    def test_all_tools_are_exposed_to_the_model(self):
        registry = ToolManager(
            [calculate_bmi, calculate, current_time, web_search]
        )

        self.assertEqual(
            [tool.name for tool in registry.tools.values()],
            ["calculate_bmi", "calculate", "current_time", "web_search"],
        )
        self.assertIs(registry.tools.get("web_search"), web_search)


if __name__ == "__main__":
    unittest.main()
