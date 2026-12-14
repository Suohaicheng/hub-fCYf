# -*- coding: utf-8 -*-
import unittest

from agent.core import AgentState, Step
from agent.planner import RulePlanner, analyse
from agent.tools.base import ToolResult


def add_result(state, tool, data, content="ok"):
    result = ToolResult(ok=True, content=content, data=data)
    state.add(Step(
        index=len(state.steps) + 1, thought="test", action=tool,
        arguments={}, observation=content, ok=True, data=data,
    ), result)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.planner = RulePlanner()

    def test_math_first(self):
        state = AgentState("计算 12 和 35 的平均数")
        decision = self.planner.next(state)
        self.assertEqual(decision.kind, "tool")
        self.assertEqual(decision.tool, "calculator")
        self.assertEqual(decision.arguments["expression"], "avg(12, 35)")

    def test_math_then_final(self):
        state = AgentState("计算 (12+35)/2")
        add_result(state, "calculator", {
            "value": 23.5, "formatted": "23.5", "expression": "(12+35)/2",
        })
        decision = self.planner.next(state)
        self.assertEqual(decision.kind, "final")
        self.assertIn("23.5", decision.answer)

    def test_math_with_explanation_calls_model(self):
        state = AgentState("计算 200 打 8 折后的价格，并用一句话说明")
        first = self.planner.next(state)
        self.assertEqual(first.tool, "calculator")
        add_result(state, "calculator", {
            "value": 160.0, "formatted": "160", "expression": "200 * 0.8",
        })
        second = self.planner.next(state)
        self.assertEqual(second.tool, "local_lm")
        self.assertIn("200 * 0.8", second.arguments["instruction"])

    def test_knowledge(self):
        state = AgentState("介绍一下杭州")
        decision = self.planner.next(state)
        self.assertEqual(decision.tool, "knowledge_search")

    def test_stats(self):
        state = AgentState("统计这段话有多少字：今天天气很好")
        decision = self.planner.next(state)
        self.assertEqual(decision.tool, "text_stats")
        self.assertEqual(decision.arguments["text"], "今天天气很好")

    def test_open_question_uses_model(self):
        state = AgentState("请把这句话翻译成英文：今天天气很好")
        decision = self.planner.next(state)
        self.assertEqual(decision.tool, "local_lm")

    def test_smalltalk_is_direct(self):
        state = AgentState("你好")
        decision = self.planner.next(state)
        self.assertEqual(decision.kind, "final")
        self.assertIn("calculator", decision.answer)

    def test_analyse(self):
        intent = analyse("计算 12 和 35 的平均数")
        self.assertTrue(intent["math"])
        self.assertFalse(intent["lm"])
        intent = analyse("介绍一下杭州")
        self.assertTrue(intent["search"])
        self.assertTrue(intent["lm"])


if __name__ == "__main__":
    unittest.main()
