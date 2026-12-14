import copy
import unittest

from toolcall.agent import Agent
from toolcall.llm import LLMError
from toolcall.models import ModelReply
from toolcall.types import ToolCall


class FakeModel:
    backend = "fake"
    name = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class LoopModel:
    """永远要求调工具；收尾调用（tools=None）时给总结。"""

    backend = "fake"
    name = "loop-model"

    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools})
        if tools is None:
            return ModelReply(content="收尾总结")
        return ModelReply(
            tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression":"1+1"}')],
            usage={"prompt": 1, "completion": 1, "total": 2},
        )


class FailingSummaryModel(LoopModel):
    def chat(self, messages, tools=None):
        if tools is None:
            raise LLMError("summary failed")
        return super().chat(messages, tools)


def calculator_call(call_id="c1", expression="2+3") -> ModelReply:
    return ModelReply(
        content="我来算一下。",
        tool_calls=[ToolCall(id=call_id, name="calculator", arguments=f'{{"expression":"{expression}"}}')],
        usage={"prompt": 10, "completion": 5, "total": 15},
    )


class AgentLoopTest(unittest.TestCase):
    def test_tool_call_then_final(self):
        model = FakeModel([calculator_call(), ModelReply(content="答案是 5。")])
        trace = Agent(model, max_steps=4).run("2+3 等于多少？")

        self.assertEqual(len(trace.steps), 1)
        self.assertEqual(trace.steps[0].tool, "calculator")
        self.assertTrue(trace.steps[0].ok)
        self.assertEqual(trace.final_answer, "答案是 5。")
        self.assertEqual(trace.stopped_reason, "final")
        self.assertEqual(trace.usage["total"], 15)

    def test_no_tool_direct_answer(self):
        model = FakeModel([ModelReply(content="你好，我是助手。")])
        trace = Agent(model).run("你好")
        self.assertEqual(trace.steps, [])
        self.assertEqual(trace.final_answer, "你好，我是助手。")

    def test_empty_content_has_fallback(self):
        model = FakeModel([ModelReply(content="")])
        trace = Agent(model).run("你好")
        self.assertIn("没有返回内容", trace.final_answer)

    def test_multiple_calls_in_one_message_are_backfilled_in_order(self):
        two_calls = ModelReply(
            content="两个都算。",
            tool_calls=[
                ToolCall(id="a", name="calculator", arguments='{"expression":"1+1"}'),
                ToolCall(id="b", name="calculator", arguments='{"expression":"2+2"}'),
            ],
            usage={"total": 20},
        )
        model = FakeModel([two_calls, ModelReply(content="分别是 2 和 4。")])
        trace = Agent(model, max_steps=4).run("1+1 和 2+2")

        self.assertEqual(len(trace.steps), 2)
        second_request = model.calls[1]["messages"]
        roles = [message["role"] for message in second_request]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual(len(second_request[2]["tool_calls"]), 2)
        self.assertEqual(second_request[3]["tool_call_id"], "a")
        self.assertEqual(second_request[4]["tool_call_id"], "b")

    def test_bad_json_arguments_are_fed_back(self):
        bad = ModelReply(
            tool_calls=[ToolCall(id="c1", name="calculator", arguments="{not json")],
            usage={"total": 3},
        )
        model = FakeModel([bad, ModelReply(content="我会重新生成参数。")])
        trace = Agent(model, max_steps=3).run("算一下")

        self.assertEqual(len(trace.steps), 1)
        self.assertFalse(trace.steps[0].ok)
        self.assertEqual(trace.steps[0].error_type, "bad_arguments")
        tool_message = model.calls[1]["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertIn("不是合法 JSON", tool_message["content"])

    def test_unknown_tool_is_reported(self):
        reply = ModelReply(
            tool_calls=[ToolCall(id="c1", name="get_weather", arguments='{"city":"北京"}')],
        )
        model = FakeModel([reply, ModelReply(content="没有这个工具。")])
        trace = Agent(model).run("北京天气")
        self.assertFalse(trace.steps[0].ok)
        self.assertEqual(trace.steps[0].error_type, "unknown_tool")

    def test_max_steps_triggers_forced_summary_without_tools(self):
        model = LoopModel()
        trace = Agent(model, max_steps=2).run("一直算")

        self.assertEqual(len(trace.steps), 2)
        self.assertEqual(trace.stopped_reason, "max_steps")
        self.assertEqual(trace.final_answer, "收尾总结")
        self.assertIsNone(model.calls[-1]["tools"])

    def test_step_limit_in_the_middle_of_a_multi_call_turn(self):
        two_calls = ModelReply(
            tool_calls=[
                ToolCall(id="a", name="calculator", arguments='{"expression":"1+1"}'),
                ToolCall(id="b", name="calculator", arguments='{"expression":"2+2"}'),
            ],
        )
        model = FakeModel([two_calls, ModelReply(content="只完成了一个。")])
        trace = Agent(model, max_steps=1).run("算两个")

        self.assertEqual(len(trace.steps), 1)
        self.assertEqual(trace.stopped_reason, "max_steps")
        messages = model.calls[1]["messages"]
        tool_messages = [message for message in messages if message["role"] == "tool"]
        self.assertEqual(len(tool_messages), 2)
        self.assertIn("未执行", tool_messages[1]["content"])

    def test_usage_is_not_double_counted_for_multi_calls(self):
        two_calls = ModelReply(
            tool_calls=[
                ToolCall(id="a", name="calculator", arguments='{"expression":"1+1"}'),
                ToolCall(id="b", name="calculator", arguments='{"expression":"2+2"}'),
            ],
            usage={"prompt": 10, "completion": 5, "total": 15},
        )
        model = FakeModel([two_calls, ModelReply(content="完成", usage={"total": 7})])
        trace = Agent(model, max_steps=4).run("两个计算")
        self.assertEqual(trace.usage["total"], 22)

    def test_llm_error_is_captured(self):
        model = FakeModel([LLMError("network down")])
        trace = Agent(model).run("任意问题")
        self.assertEqual(trace.stopped_reason, "llm_error")
        self.assertIn("network down", trace.final_answer)

    def test_summary_failure_is_explained(self):
        trace = Agent(FailingSummaryModel(), max_steps=1).run("一直算")
        self.assertEqual(trace.stopped_reason, "max_steps")
        self.assertIn("收尾回答失败", trace.final_answer)


if __name__ == "__main__":
    unittest.main()
