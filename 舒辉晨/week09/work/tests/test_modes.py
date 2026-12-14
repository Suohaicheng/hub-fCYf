"""
两种「跨边界」接法的测试：子进程命令行、跨进程 JSON-RPC。

这两个测试跑的是真东西：真的起子进程、真的走 stdio。
所以它们同时也在验证「工具服务能不能脱离 Agent 独立运行」。

跑法：
  "D:/sdk/miniconda3/envs/py312/python.exe" -m unittest tests.test_modes -v
"""

import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modes.cli.runner import ALLOWED_SUBCOMMANDS, CliProvider  # noqa: E402
from modes.mcp.runner import McpProvider, McpSession, _mcp_tools_to_openai  # noqa: E402


class CliProviderTest(unittest.TestCase):
    def test_runs_real_subprocess(self):
        provider = CliProvider()
        res = asyncio.run(provider.call("run_cli", {"command": 'calc --expression "2+2"'}))
        self.assertTrue(res["ok"], res.get("content"))
        self.assertIn("4", res["content"])
        self.assertGreaterEqual(res["latency_ms"], 0)

    def test_whitelist_blocks_shell(self):
        provider = CliProvider()
        for bad in ("rm -rf /", "curl http://example.com", "calc 2+2 | rm -rf /"):
            res = asyncio.run(provider.call("run_cli", {"command": bad}))
            self.assertFalse(res["ok"])
            self.assertIn("命令被拒绝", res["content"])

    def test_whitelist_message_lists_allowed(self):
        provider = CliProvider()
        res = asyncio.run(provider.call("run_cli", {"command": "delete --id 1"}))
        self.assertFalse(res["ok"])
        self.assertIn("白名单", res["content"])
        self.assertIn("calc", res["content"])

    def test_unknown_tool_name(self):
        provider = CliProvider()
        res = asyncio.run(provider.call("get_weather", {"city": "杭州"}))
        self.assertFalse(res["ok"])
        self.assertIn("run_cli", res["content"])

    def test_empty_command(self):
        provider = CliProvider()
        res = asyncio.run(provider.call("run_cli", {"command": "   "}))
        self.assertFalse(res["ok"])

    def test_tool_failure_maps_to_error_type(self):
        provider = CliProvider()
        res = asyncio.run(provider.call("run_cli", {"command": 'unit --value 1 --from-unit parsec --to-unit km'}))
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "exec_error")

    def test_only_six_subcommands_exposed(self):
        self.assertEqual(
            ALLOWED_SUBCOMMANDS, {"time", "calc", "unit", "weather", "fx", "todo"}
        )


class McpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = McpSession()
        cls.session.initialize()
        cls.tools = cls.session.list_tools()

    @classmethod
    def tearDownClass(cls):
        cls.session.close()

    def test_tool_discovery(self):
        names = {t["name"] for t in self.tools}
        self.assertEqual(
            names,
            {
                "get_current_time",
                "calculate",
                "convert_unit",
                "get_weather",
                "convert_currency",
                "manage_todos",
            },
        )
        for t in self.tools:
            self.assertIn("inputSchema", t)

    def test_schema_converts_to_openai_format(self):
        specs = _mcp_tools_to_openai(self.tools)
        self.assertEqual(len(specs), 6)
        self.assertEqual(specs[0]["type"], "function")
        self.assertIn("parameters", specs[0]["function"])

    def test_call_tool_roundtrip(self):
        res = self.session.call_tool("calculate", {"expression": "60*60"})
        self.assertTrue(res["content"][0]["text"])
        self.assertFalse(res["isError"])

    def test_provider_parses_envelope(self):
        provider = McpProvider(self.session, _mcp_tools_to_openai(self.tools))
        ok = asyncio.run(provider.call("calculate", {"expression": "6*7"}))
        self.assertTrue(ok["ok"])
        self.assertIn("42", ok["content"])

        bad = asyncio.run(provider.call("calculate", {"expression": "__import__('os')"}))
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error_type"], "exec_error")

    def test_unknown_tool_is_error(self):
        res = self.session.call_tool("no_such_tool", {})
        self.assertTrue(res["isError"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
