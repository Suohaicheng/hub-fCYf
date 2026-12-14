"""基础测试：运算边界、ReAct 消息回填、轨迹落盘和 Web 接口。

用预设响应代替真实模型，避免网络和费用影响测试；实际运算函数仍正常执行。
测试中的临时目录在结束后清理，不会修改用户的历史轨迹。
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from calculator.agent import run_agent
from calculator.server import app
from calculator.tools import dispatch, tool_specs


def call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments),
    }}


class ToolTests(unittest.TestCase):
    def test_all_tools(self):
        cases = [
            ("add", {"a": 3, "b": 5}, 8), ("subtract", {"a": 3, "b": 5}, -2),
            ("multiply", {"a": -2, "b": 3}, -6), ("divide", {"a": 9, "b": 2}, 4.5),
            ("square", {"x": 8}, 64), ("square_root", {"x": 144}, 12),
            ("power", {"a": 2, "b": -3}, 0.125), ("percentage", {"x": 15}, .15),
            ("reciprocal", {"x": 4}, .25), ("negate", {"x": -3}, 3),
            ("modulo", {"a": 7, "b": 3}, 1), ("factorial", {"x": 5}, 120),
            ("logarithm", {"x": 8, "base": 2}, 3), ("sine", {"x": 0}, 0),
            ("cosine", {"x": 0}, 1),
        ]
        self.assertEqual(len(cases), len(tool_specs()))
        for name, args, expected in cases:
            with self.subTest(name=name):
                result = dispatch(name, args)
                self.assertTrue(result["ok"])
                self.assertAlmostEqual(result["value"], expected)

    def test_invalid_inputs(self):
        for name, args in [
            ("divide", {"a": 1, "b": 0}), ("square_root", {"x": -1}),
            ("power", {"a": -1, "b": .5}), ("factorial", {"x": 171}),
            ("factorial", {"x": 1.5}), ("logarithm", {"x": 1, "base": 1}),
            ("add", {"a": True, "b": 1}), ("add", {"a": "1", "b": 2}),
            ("add", {"a": 1}), ("add", {"a": 1, "b": 2, "extra": 3}),
            ("square", {"x": float("inf")}), ("square", {"x": float("nan")}),
            ("add", []), ("eval", {"x": "__import__('os')"}),
        ]:
            with self.subTest(name=name, args=args):
                self.assertFalse(dispatch(name, args)["ok"])


class AgentTests(unittest.TestCase):
    def run_script(self, replies, **kwargs):
        """按顺序返回预设模型响应，同时收集每轮上下文和每次推送前的磁盘快照。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        snapshots = []
        messages_seen = []

        def chat(messages, tools):
            messages_seen.append(copy.deepcopy(messages))
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply, {"prompt": 10, "completion": 2}

        def emit(event):
            # 事件推给前端前必须已经落盘；直接在 emit 回调里读文件验证这个时序。
            saved = json.loads((Path(temporary.name) / f"{event['trace_id']}.json").read_text(encoding="utf-8"))
            snapshots.append(saved)

        trace = run_agent("(3+5)²/4", chat=chat, emit=emit, trace_dir=temporary.name, **kwargs)
        return trace, messages_seen, snapshots

    def test_dependent_chain_and_token_totals(self):
        trace, seen, snapshots = self.run_script([
            {"tool_calls": [call("add", {"a": 3, "b": 5})]},
            {"tool_calls": [call("square", {"x": 8}, "call_2")]},
            {"tool_calls": [call("divide", {"a": 64, "b": 4}, "call_3")]},
            {"content": "结果是 16"},
        ])
        self.assertEqual(trace["status"], "completed")
        self.assertEqual([s["value"] for s in trace["steps"]], [8, 64, 16])
        self.assertEqual(trace["total_tokens"], {"prompt": 40, "completion": 8})
        self.assertEqual(json.loads(seen[1][-1]["content"])["value"], 8)
        self.assertEqual(snapshots[-1]["status"], "completed")

    def test_parallel_calls_get_individual_replies(self):
        trace, seen, _ = self.run_script([
            {"tool_calls": [call("square", {"x": 3}, "a"), call("square_root", {"x": 16}, "b")]},
            {"content": "分别为 9 和 4"},
        ])
        self.assertEqual(trace["status"], "completed")
        self.assertEqual([m["tool_call_id"] for m in seen[1] if m["role"] == "tool"], ["a", "b"])

    def test_malformed_arguments_and_unknown_tool_recorded(self):
        bad_call = call("add", {})
        bad_call["function"]["arguments"] = "{oops"
        trace, _, _ = self.run_script([
            {"tool_calls": [bad_call, call("unknown", {}, "other")]}, {"content": "工具执行失败"},
        ])
        self.assertTrue(all(not s["ok"] for s in trace["steps"]))
        self.assertIn("合法 JSON", trace["steps"][0]["error"])

    def test_failure_preserves_partial_trace(self):
        trace, _, snapshots = self.run_script([
            {"tool_calls": [call("divide", {"a": 1, "b": 0})]}, RuntimeError("测试服务中断"),
        ])
        self.assertEqual(trace["status"], "failed")
        self.assertEqual(len(trace["steps"]), 1)
        self.assertIn("除数", trace["steps"][0]["error"])
        self.assertEqual(snapshots[-1]["error"], "测试服务中断")

    def test_budget_limits_execution(self):
        trace, _, _ = self.run_script([
            {"tool_calls": [call("add", {"a": 1, "b": 2}), call("square", {"x": 3}, "b")]},
        ], max_steps=1)
        self.assertEqual(trace["status"], "failed")
        self.assertTrue(trace["steps"][0]["ok"])
        self.assertFalse(trace["steps"][1]["ok"])

    def test_answer_without_tool_is_rejected(self):
        trace, _, _ = self.run_script([{"content": "16"}])
        self.assertEqual(trace["status"], "failed")
        self.assertIn("未调用", trace["error"])

    def test_nonfinite_model_arguments_still_persist(self):
        for raw in ('{"x": NaN}', '{"x": 1e400}'):
            bad_call = call("square", {})
            bad_call["function"]["arguments"] = raw
            trace, _, snapshots = self.run_script([
                {"tool_calls": [bad_call]}, {"content": "参数无效"},
            ])
            self.assertFalse(trace["steps"][0]["ok"])
            self.assertIsNone(trace["steps"][0]["arguments"])
            self.assertEqual(len(snapshots[-1]["steps"]), 1)


class ApiTests(unittest.TestCase):
    def test_endpoints_and_input_validation(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(len(client.get("/api/tools").json()), 15)
            self.assertEqual(client.post("/api/calculate", json={"question": " "}).status_code, 422)
            self.assertEqual(client.post("/api/calculate", json={"question": "1+2", "max_steps": 0}).status_code, 422)
            self.assertEqual(client.get("/api/trajectories/not-a-valid-id").status_code, 404)

    def test_stream_history_and_export(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory, patch("calculator.agent.TRACE_DIR", Path(directory)), patch(
            "calculator.llm.chat", side_effect=[
                ({"tool_calls": [call("add", {"a": 1, "b": 2})]}, {"prompt": 1, "completion": 1}),
                ({"content": "结果为 3"}, {"prompt": 2, "completion": 1}),
            ]
        ), TestClient(app) as client:
            response = client.post("/api/calculate", json={"question": "1+2"})
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            self.assertEqual(events[-1]["type"], "final")
            trace = events[-1]["trajectory"]
            self.assertEqual(trace["steps"][0]["value"], 3)
            self.assertEqual(client.get("/api/trajectories").json()[0]["id"], trace["id"])
            exported = client.get(f"/api/trajectories/{trace['id']}?download=true")
            self.assertIn("attachment", exported.headers["content-disposition"])
            self.assertEqual(exported.json()["final_answer"], "结果为 3")


if __name__ == "__main__":
    unittest.main()
