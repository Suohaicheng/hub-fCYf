"""接入方式测试：模型响应可替换，但 CLI 和 MCP 必须启动真实工具进程。

逐项比较三种方式的计算结果，验证 MCP 工具发现和错误标记、CLI 命令限制，
再通过 HTTP 流式接口验证模式信息与轨迹保存，防止只是切换了页面上的名称。
"""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from calculator.agent import run_agent
from calculator.providers import CliProvider, ROOT, open_provider
from calculator.server import app
from calculator.tools import tool_specs


def call(name, args, index):
    return {"type": "function", "id": f"call_{index}",
            "function": {"name": name, "arguments": json.dumps(args)}}


def script(mode):
    """构造同一计算的模型决策序列；CLI 用命令字符串，另两种用具体运算工具。"""
    operations = [("add", {"a": 3, "b": 5}), ("square", {"x": 8}),
                  ("divide", {"a": 64, "b": 4})]
    replies = []
    for i, (name, args) in enumerate(operations):
        if mode == "cli":
            command = name + " " + " ".join(f"--{k}={v}" for k, v in args.items())
            replies.append({"tool_calls": [call("run_cli", {"command": command}, i)]})
        else:
            replies.append({"tool_calls": [call(name, args, i)]})
    replies.append({"content": "结果是 16"})
    return [(reply, {"prompt": 1, "completion": 1}) for reply in replies]


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_processes_and_registry(self):
        cases = [
            ("add", {"a": 3, "b": 5}, 8), ("subtract", {"a": 3, "b": 5}, -2),
            ("multiply", {"a": -2, "b": 3}, -6), ("divide", {"a": 9, "b": 2}, 4.5),
            ("square", {"x": 8}, 64), ("square_root", {"x": 144}, 12),
            ("power", {"a": 2, "b": -3}, .125), ("percentage", {"x": 15}, .15),
            ("reciprocal", {"x": 4}, .25), ("negate", {"x": -3}, 3),
            ("modulo", {"a": 7, "b": 3}, 1), ("factorial", {"x": 5}, 120),
            ("logarithm", {"x": 8, "base": 2}, 3), ("sine", {"x": 0}, 0),
            ("cosine", {"x": 0}, 1), ("divide", {"a": 1, "b": 0}, None),
            ("square_root", {"x": -1}, None),
        ]
        for mode in ("function_call", "cli", "mcp"):
            with self.subTest(mode=mode):
                async with open_provider(mode) as provider:
                    if mode == "mcp":
                        self.assertEqual([s['function']['name'] for s in provider.specs()],
                                         [s['function']['name'] for s in tool_specs()])
                    for name, args, expected in cases:
                        actual_name = "run_cli" if mode == "cli" else name
                        actual_args = {"command": name + " " + " ".join(f"--{k}={v}" for k, v in args.items())} if mode == "cli" else args
                        result = await provider.call(actual_name, actual_args)
                        self.assertEqual(result["ok"], expected is not None, result)
                        self.assertEqual(result["transport"]["kind"], mode)
                        if expected is not None:
                            self.assertAlmostEqual(result["value"], expected)
                        elif mode == "mcp":
                            self.assertTrue(result["transport"]["is_error"])

    async def test_cli_rejects_arbitrary_commands_and_bad_arguments(self):
        provider = CliProvider()
        for command in ('python -c "print(1)"', 'add --a 1 --b 2; echo hacked',
                        'add --a 1 --b 2 && whoami', 'square --x nan',
                        'square --x inf', 'square --x nope', 'add --a 1', 'add "'):
            result = await provider.call("run_cli", {"command": command})
            self.assertFalse(result["ok"], command)
        self.assertFalse((await provider.call("square", {"x": 1}))["ok"])
        with patch("calculator.providers.subprocess.run", side_effect=subprocess.TimeoutExpired("test", 15)):
            self.assertIn("15 秒", (await provider.call("run_cli", {"command": "square --x 2"}))["error"])

    async def test_mcp_invalid_tools_return_errors(self):
        async with open_provider("mcp") as provider:
            for name, args in [("unknown", {}), ("add", {"a": "x", "b": 2})]:
                self.assertFalse((await provider.call(name, args))["ok"])


class ModeIntegrationTests(unittest.TestCase):
    def test_all_modes_stream_and_persist(self):
        for mode in ("function_call", "cli", "mcp"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, patch(
                "calculator.agent.TRACE_DIR", Path(directory)
            ), patch("calculator.llm.chat", side_effect=script(mode)), TestClient(app) as client:
                response = client.post("/api/calculate", json={"question": "(3+5)²/4", "mode": mode})
                events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
                trace = events[-1]["trajectory"]
                self.assertEqual(trace["mode"], mode)
                self.assertEqual(trace["status"], "completed", trace.get("error"))
                self.assertEqual([s["value"] for s in trace["steps"]], [8, 64, 16])
                self.assertTrue(all(s["transport"]["kind"] == mode for s in trace["steps"]))
                ready = next(e for e in events if e["type"] == "transport_ready")
                self.assertEqual(len(ready["tools"]), 1 if mode == "cli" else 15)
                self.assertEqual(client.get("/api/trajectories").json()[0]["mode"], mode)
                saved = client.get(f"/api/trajectories/{trace['id']}").json()
                self.assertEqual(saved["steps"][-1]["value"], 16)

    def test_unknown_mode_and_setup_failure(self):
        with TestClient(app) as client:
            self.assertEqual(client.post("/api/calculate", json={"question": "1+2", "mode": "shell"}).status_code, 422)
        with tempfile.TemporaryDirectory() as directory:
            trace = run_agent("1+2", mode="unknown", trace_dir=directory)
            self.assertEqual(trace["status"], "failed")
            self.assertTrue((Path(directory) / f"{trace['id']}.json").is_file())

    def test_standalone_cli(self):
        process = subprocess.run([sys.executable, str(ROOT / "calculator" / "toolcli.py"),
                                  "add", "--a=-2", "--b=3"], capture_output=True, text=True,
                                 encoding="utf-8", timeout=15)
        self.assertEqual(process.returncode, 0)
        self.assertEqual(json.loads(process.stdout)["value"], 1)


if __name__ == "__main__":
    unittest.main()
