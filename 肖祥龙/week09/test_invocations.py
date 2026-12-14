"""覆盖调用失败时的超时、断连和响应检查。"""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

from mcp import StdioServerParameters

import cli
import main as demo
import matching
from function_call import dispatch_tool_calls

REQUEST = {"sentence1": "怎么还款", "sentence2": "还款方式"}
RESULT = {"score": 0.87, "threshold": 0.52, "label": 1, "model": "model_hard_negatives"}
MCP_FIXTURE = """
from mcp.server.fastmcp import FastMCP

server = FastMCP('test', log_level='CRITICAL')

@server.tool()
def match_texts(sentence1: str, sentence2: str):
    {behavior}

server.run(transport='stdio')
"""


class LocalInvocationTests(unittest.TestCase):
    def test_function_call_rejects_empty_list(self):
        with self.assertRaisesRegex(ValueError, "非空列表"):
            dispatch_tool_calls([])

    def test_function_call_validates_arguments(self):
        for name, arguments, error in (
            ("other_tool", "{}", "名称无效"),
            ("match_texts", "", "arguments 为空"),
            ("match_texts", "{", "有效 JSON"),
            ("match_texts", '{"sentence1":"还款"}', "两个参数"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                dispatch_tool_calls([{"type": "function", "function": {"name": name, "arguments": arguments}}])

    def test_blank_input(self):
        with self.assertRaisesRegex(ValueError, "sentence1 必须是非空文本"):
            matching.match_texts(" \n", "还款")

    def test_missing_checkpoint_reports_path(self):
        missing = demo.PROJECT_DIR / "missing-checkpoint.pt"
        with (
            patch.object(matching, "CHECKPOINT", missing),
            patch.object(matching, "_matcher", None),
            self.assertRaisesRegex(FileNotFoundError, "missing-checkpoint"),
        ):
            matching.match_texts(**REQUEST)

    def test_cli_invalid_responses(self):
        for code, stdout, stderr, error in (
            (0, " \n", "", "标准输出为空"),
            (0, "not json", "", "有效 JSON"),
            (1, "", "检查点不存在", "退出码为 1：检查点不存在"),
        ):
            completed = subprocess.CompletedProcess([], code, stdout, stderr)
            with (
                self.subTest(error=error),
                patch.object(demo.subprocess, "run", return_value=completed),
                self.assertRaisesRegex(RuntimeError, error),
            ):
                demo._invoke_cli(REQUEST)

    def test_cli_timeout(self):
        failure = subprocess.TimeoutExpired(cmd="cli.py", timeout=0.01)
        with patch.object(demo.subprocess, "run", side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, "运行超时"):
                demo._invoke_cli(REQUEST, timeout=0.01)

    def test_cli_caller_reads_result_amid_diagnostics(self):
        line = json.dumps(RESULT)
        for stdout in (f"{line}\n额外输出\n", f'{{"event":"startup"}}\n{line}\n{line}\n'):
            completed = subprocess.CompletedProcess([], 0, stdout, "")
            with patch.object(demo.subprocess, "run", return_value=completed):
                self.assertEqual(demo._invoke_cli(REQUEST), RESULT)

    def test_cli_caller_rejects_conflicting_results(self):
        stdout = f"{json.dumps(RESULT)}\n{json.dumps(dict(RESULT, score=0.88))}\n"
        completed = subprocess.CompletedProcess([], 0, stdout, "")
        with patch.object(demo.subprocess, "run", return_value=completed):
            with self.assertRaisesRegex(RuntimeError, "多条不同的模型结果"):
                demo._invoke_cli(REQUEST)

    def test_cli_writes_model_diagnostics_to_stderr(self):
        def match_with_diagnostics(*_sentences):
            print("模型加载日志")
            return RESULT

        output, error = StringIO(), StringIO()
        with (
            patch.object(sys, "argv", ["cli.py", *REQUEST.values()]),
            patch.object(cli, "match_texts", side_effect=match_with_diagnostics),
            redirect_stdout(output),
            redirect_stderr(error),
        ):
            self.assertEqual(cli.main(), 0)
        self.assertEqual(json.loads(output.getvalue()), RESULT)
        self.assertEqual(error.getvalue().strip(), "模型加载日志")


class McpInvocationTests(unittest.IsolatedAsyncioTestCase):
    async def _invoke_fixture(self, code: str, timeout: float = 15.0):
        process = StdioServerParameters(command=sys.executable, args=["-B", "-X", "utf8", "-c", code])
        with patch("mcp.StdioServerParameters", return_value=process):
            return await demo._invoke_mcp([REQUEST], timeout=timeout)

    async def test_mcp_handshake_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "超时"):
            await self._invoke_fixture("import time; time.sleep(30)", timeout=0.25)

    async def test_mcp_connection_closed(self):
        with self.assertRaisesRegex(RuntimeError, "连接已断开"):
            await self._invoke_fixture("pass")

    async def test_mcp_empty_result(self):
        with self.assertRaisesRegex(RuntimeError, "结构化结果为空"):
            await self._invoke_fixture(MCP_FIXTURE.format(behavior="return []"))

    async def test_mcp_tool_error(self):
        with self.assertRaisesRegex(RuntimeError, "调用工具.+模型不可用"):
            code = MCP_FIXTURE.format(behavior="raise ValueError('模型不可用')")
            await self._invoke_fixture(code)
