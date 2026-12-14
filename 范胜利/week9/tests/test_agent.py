# -*- coding: utf-8 -*-
import unittest

from agent.core import Agent, Decision, compose_answer, AgentState, Step
from agent.tools.base import Tool, ToolRegistry, ToolResult, ToolSpec


class EchoTool(Tool):
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo", description="echo",
            parameters={"type": "object", "properties": {"text": {"type": "string"}},
                        "required": ["text"]},
        )

    def _run(self, text: str) -> ToolResult:
        if text == "boom":
            raise RuntimeError("boom")
        return ToolResult(ok=True, content=f"echo:{text}", data={"text": text})


class ScriptedPlanner:
    name = "scripted"

    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.index = 0

    def next(self, state):
        decision = self.decisions[min(self.index, len(self.decisions) - 1)]
        self.index += 1
        return decision


def make_agent(decisions):
    return Agent(ToolRegistry([EchoTool()]), ScriptedPlanner(decisions), max_steps=4)


class AgentTests(unittest.TestCase):
    def test_tool_then_final(self):
        agent = make_agent([
            Decision(kind="tool", tool="echo", arguments={"text": "hi"}, thought="test"),
            Decision(kind="final", answer="done", thought="finish"),
        ])
        result = agent.run("hello")
        self.assertEqual(result.answer, "done")
        self.assertEqual(len(result.steps), 1)
        self.assertTrue(result.steps[0].ok)
        self.assertEqual(result.steps[0].observation, "echo:hi")

    def test_tool_error_is_observed(self):
        agent = make_agent([
            Decision(kind="tool", tool="echo", arguments={"text": "boom"}),
            Decision(kind="final", answer="fallback"),
        ])
        result = agent.run("hello")
        self.assertFalse(result.steps[0].ok)
        self.assertIn("RuntimeError", result.steps[0].error)
        self.assertTrue(any("echo" in w for w in result.warnings))

    def test_duplicate_tool_stops(self):
        agent = make_agent([
            Decision(kind="tool", tool="echo", arguments={"text": "a"}),
            Decision(kind="tool", tool="echo", arguments={"text": "b"}),
        ])
        result = agent.run("hello")
        self.assertEqual(len(result.steps), 1)
        self.assertTrue(any("已执行" in w for w in result.warnings))

    def test_missing_parameter_is_observed(self):
        agent = make_agent([
            Decision(kind="tool", tool="echo", arguments={}),
            Decision(kind="final", answer="no"),
        ])
        result = agent.run("hello")
        self.assertFalse(result.steps[0].ok)
        self.assertIn("缺少必填参数", result.steps[0].error)

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            make_agent([]).run("  ")

    def test_compose_math(self):
        state = AgentState("计算")
        state.add(Step(
            index=1, thought="", action="calculator", arguments={},
            observation="", ok=True,
            data={"value": 42.0, "formatted": "42", "expression": "6*7"},
        ), ToolResult(ok=True, content="", data={
            "value": 42.0, "formatted": "42", "expression": "6*7",
        }))
        answer = compose_answer(state)
        self.assertIn("42", answer)
        self.assertIn("6*7", answer)


if __name__ == "__main__":
    unittest.main()
