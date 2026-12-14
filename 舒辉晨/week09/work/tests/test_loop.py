"""
循环层测试：用一个「脚本化的假模型」驱动真实的工具与真实的循环。

为什么这么做：
  真模型的输出不可控，单元测试没法断言。但循环要处理的四种情况
  （单调用 / 一条消息多调用 / 参数不是合法 JSON / 步数用完）是确定的，
  用脚本化的 Reply 序列就能精确复现——这也是验证「工具调用闭环」最省的办法：
  不花 token，也不需要 API Key。

跑法：
  "D:/sdk/miniconda3/envs/py312/python.exe" -m unittest tests.test_loop -v
"""

import asyncio
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import llm_client  # noqa: E402
from common.llm_client import Reply, ToolCall  # noqa: E402
from harness.react import run_agent  # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402

USAGE = {"prompt": 100, "completion": 20, "total": 120}


def call(name: str, args: dict, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(args, ensure_ascii=False))


class FakeModel:
    """按顺序吐出预设的 Reply，并记录每次请求的 messages 快照。"""

    def __init__(self, replies: list[Reply]):
        self._replies = list(replies)
        self.requests: list[list[dict]] = []

    def __call__(self, messages, tools=None, **kwargs):
        self.requests.append([dict(m) for m in messages])
        if not self._replies:
            raise AssertionError("请求次数超出脚本预设：循环可能没有按预期收尾")
        return self._replies.pop(0)


class LoopTest(unittest.TestCase):
    def setUp(self):
        self._orig = llm_client.chat

    def tearDown(self):
        llm_client.chat = self._orig

    def _run(self, replies, question="测试问题", max_steps=8):
        fake = FakeModel(replies)
        llm_client.chat = fake
        traj = asyncio.run(
            run_agent(question, FunctionCallProvider(), max_steps=max_steps)
        )
        return traj, fake

    def test_single_call_then_answer(self):
        traj, fake = self._run(
            [
                Reply(content="", tool_calls=[call("calculate", {"expression": "(128*3-24)/4"})], usage=USAGE),
                Reply(content="结果是 90。", tool_calls=[], usage=USAGE),
            ]
        )
        self.assertEqual(traj.step_count, 1)
        self.assertEqual(traj.steps[0].tool, "calculate")
        self.assertTrue(traj.steps[0].ok)
        self.assertIn("90", traj.steps[0].observation)
        self.assertEqual(traj.final_answer, "结果是 90。")
        self.assertEqual(traj.total_tokens["total"], 240)
        # 第一次请求只有 system + user，工具清单要一并交给模型
        self.assertEqual([m["role"] for m in fake.requests[0]], ["system", "user"])

    def test_two_calls_in_one_message_are_both_answered(self):
        traj, fake = self._run(
            [
                Reply(
                    content="",
                    tool_calls=[
                        call("get_current_time", {}, "a"),
                        call("calculate", {"expression": "1+1"}, "b"),
                    ],
                    usage=USAGE,
                ),
                Reply(content="现在是若干点，1+1=2。", tool_calls=[], usage=USAGE),
            ]
        )
        self.assertEqual(traj.step_count, 2)
        # 第二次请求里：一条 assistant（含两个 tool_calls）+ 两条 tool 结果
        second = fake.requests[1]
        self.assertEqual([m["role"] for m in second], ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual(len(second[2]["tool_calls"]), 2)
        ids = {m["tool_call_id"] for m in second[-2:]}
        self.assertEqual(ids, {"a", "b"})

    def test_invalid_json_args_do_not_kill_loop(self):
        traj, _ = self._run(
            [
                Reply(content="", tool_calls=[ToolCall("c1", "calculate", "{expression: 1+1}")], usage=USAGE),
                Reply(content="", tool_calls=[call("calculate", {"expression": "1+1"})], usage=USAGE),
                Reply(content="1+1=2。", tool_calls=[], usage=USAGE),
            ]
        )
        self.assertEqual(traj.step_count, 2)
        self.assertFalse(traj.steps[0].ok)
        self.assertEqual(traj.steps[0].error_type, "exec_error")
        self.assertIn("合法 JSON", traj.steps[0].observation)
        self.assertTrue(traj.steps[1].ok)

    def test_failure_then_recovery(self):
        traj, _ = self._run(
            [
                Reply(
                    content="先试一下换算",
                    tool_calls=[call("convert_unit", {"value": 1, "from_unit": "parsec", "to_unit": "km"})],
                    usage=USAGE,
                ),
                Reply(content="", tool_calls=[call("convert_unit", {"value": 5, "from_unit": "km", "to_unit": "mi"})], usage=USAGE),
                Reply(content="5 公里约等于 3.11 英里。", tool_calls=[], usage=USAGE),
            ]
        )
        self.assertEqual(traj.step_count, 2)
        self.assertFalse(traj.steps[0].ok)
        self.assertTrue(traj.steps[1].ok)
        self.assertEqual(traj.error_count, 1)

    def test_budget_exhausted_skips_call_but_keeps_protocol_valid(self):
        traj, fake = self._run(
            [
                Reply(
                    content="",
                    tool_calls=[
                        call("calculate", {"expression": "1+1"}, "a"),
                        call("get_current_time", {}, "b"),
                    ],
                    usage=USAGE,
                ),
                Reply(content="只能先算出来：1+1=2，时间没查。", tool_calls=[], usage=USAGE),
            ],
            max_steps=1,
        )
        self.assertEqual(traj.step_count, 1)
        self.assertEqual(traj.skipped_calls, 1)
        self.assertIn("1+1=2", traj.final_answer)
        # 收尾那次请求必须为被跳过的调用留一条 tool 消息，否则真实接口会 400
        closing = fake.requests[-1]
        tool_msgs = [m for m in closing if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertTrue(any("未执行" in m["content"] for m in tool_msgs))
        # 收尾调用的 token 也要算进去
        self.assertEqual(traj.total_tokens["total"], 240)

    def test_no_tool_call_answers_directly(self):
        traj, _ = self._run([Reply(content="这是一句闲聊的回答。", tool_calls=[], usage=USAGE)])
        self.assertEqual(traj.step_count, 0)
        self.assertEqual(traj.final_answer, "这是一句闲聊的回答。")
        self.assertEqual(traj.total_tokens["total"], 120)

    def test_no_tools_provider_still_runs(self):
        from harness.react import NoToolProvider

        fake = FakeModel([Reply(content="没有工具，我答不了实时数据。", tool_calls=[], usage=USAGE)])
        llm_client.chat = fake
        traj = asyncio.run(run_agent("今天几号", NoToolProvider()))
        self.assertEqual(traj.step_count, 0)
        self.assertEqual(fake.requests[0][0]["role"], "system")
        self.assertNotIn("tools", fake.requests[0][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
