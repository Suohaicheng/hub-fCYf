# -*- coding: utf-8 -*-
import unittest

from agent.tools.base import ToolRegistry
from agent.tools.calculator import CalculatorTool
from agent.tools.knowledge import KnowledgeTool
from agent.tools.text_stats import TextStatsTool


class TextStatsTests(unittest.TestCase):
    def test_counts(self):
        tool = TextStatsTool()
        result = tool.run(text="你好，world!\n第二行。")
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.data["chinese_chars"], 5)
        self.assertEqual(result.data["latin_words"], 1)
        self.assertEqual(result.data["lines"], 2)
        self.assertEqual(result.data["sentences"], 2)

    def test_empty(self):
        result = TextStatsTool().run(text="   ")
        self.assertFalse(result.ok)


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tool = KnowledgeTool()

    def test_hangzhou(self):
        result = self.tool.run(query="介绍一下杭州", top_k=3)
        self.assertTrue(result.ok, result.error)
        self.assertTrue(result.data["matched"])
        self.assertEqual(result.data["hits"][0]["id"], "hangzhou")

    def test_nlp(self):
        result = self.tool.run(query="NLP 是什么", top_k=3)
        self.assertTrue(result.ok, result.error)
        self.assertIn("nlp", [h["id"] for h in result.data["hits"]])

    def test_no_match(self):
        result = self.tool.run(query="量子引力统一场论", top_k=3)
        self.assertTrue(result.ok, result.error)


class RegistryTests(unittest.TestCase):
    def test_missing_argument(self):
        registry = ToolRegistry([CalculatorTool()])
        result = registry.execute("calculator", {})
        self.assertFalse(result.ok)
        self.assertIn("缺少必填参数", result.error)

    def test_unknown_tool(self):
        result = ToolRegistry([]).execute("nope", {})
        self.assertFalse(result.ok)
        self.assertIn("未注册", result.error)


if __name__ == "__main__":
    unittest.main()
