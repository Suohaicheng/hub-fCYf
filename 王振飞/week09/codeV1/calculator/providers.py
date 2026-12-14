"""工具接入适配层：让同一个 ReAct 循环驱动三种真实执行方式。

每个 Provider 提供 specs()（给模型看的工具描述）和异步 call()（实际执行）。
Function Calling 在当前进程执行；CLI 启动命令行子进程；MCP 通过协议调用独立服务。
三种方式的模型决策都使用 tool_calls，区别在工具描述的来源和实际执行路径。
"""
import asyncio
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from calculator.tools import dispatch, tool_specs

ROOT = Path(__file__).resolve().parents[1]
MODES = ("function_call", "mcp", "cli")


def failure(message):
    """把执行失败转换为统一结果，让模型和网页都能读取同一种格式。"""
    return {"ok": False, "value": None, "error": message, "latency_ms": 0}


def child_env():
    # 工具子进程只做运算，不请求模型，因此去掉这些模型相关环境变量；UTF-8 避免中文乱码。
    return {**{key: value for key, value in os.environ.items()
               if not key.upper().startswith(("LLM_", "DEEPSEEK_", "OPENAI_"))},
            "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def cli_spec():
    """CLI 只向模型暴露一个 run_cli；15 个子命令用法由同一份注册表生成，防止文档漂移。"""
    commands = [f"{s['function']['name']} " + " ".join(
        f"--{p} <数字>" for p in s['function']['parameters']['required'])
        + "：" + s['function']['description'] for s in tool_specs()]
    return {"type": "function", "function": {
        "name": "run_cli", "description": "执行计算器命令行子命令。不含 python 或文件名，不支持 shell。\n"
        + "\n".join(commands) + "\n例如 add --a 3 --b 5；负数可写为 --a=-3。",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "计算子命令，如 square --x 8"}},
            "required": ["command"], "additionalProperties": False}}}


class FunctionCallProvider:
    """直接调用模式：模型返回如 add(a=3,b=5)，当前 Python 进程分派并执行。"""
    name = "function_call"

    def specs(self):
        return tool_specs()

    async def call(self, name, arguments):
        return {**dispatch(name, arguments), "transport": {"kind": self.name}}


class CliProvider:
    """命令行模式：模型返回 run_cli(command='add --a 3 --b 5')。"""
    name = "cli"

    def specs(self):
        return [cli_spec()]

    async def call(self, name, arguments):
        started = time.perf_counter()
        if name != "run_cli" or not isinstance(arguments, dict) or set(arguments) != {"command"}:
            return failure("CLI 模式只允许 run_cli(command)")
        command = arguments["command"]
        if not isinstance(command, str) or not command.strip() or len(command) > 2000:
            return failure("command 必须是 1~2000 字符的计算子命令")
        try:
            # shlex 只把字符串拆为参数；它不会执行命令。子命令名称还要通过运算白名单。
            argv = shlex.split(command)
            if not argv or argv[0] not in {s['function']['name'] for s in tool_specs()}:
                return failure("不允许此子命令，只能使用计算器运算工具")
            # 固定 Python 与脚本路径，shell=False，不把模型文本交给 PowerShell/cmd 执行。
            # 子进程等待是阻塞操作，放到线程里；15 秒超时后 subprocess.run 会终止并回收子进程。
            proc = await asyncio.to_thread(subprocess.run,
                [sys.executable, "-X", "utf8", str(ROOT / "calculator" / "toolcli.py"), *argv],
                capture_output=True, text=True, encoding="utf-8", shell=False, timeout=15,
                env=child_env(), cwd=str(ROOT))
            # stdout 是机器读取的 JSON 协议；退出码非零时也可能携带合法的数学错误结果。
            result = json.loads(proc.stdout)
            if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
                raise ValueError("CLI 返回格式错误")
            if proc.returncode and result["ok"]:
                raise ValueError("CLI 非正常退出")
            # 除运算结果外保存实际命令、拆分参数和退出码，便于回放与讲解子进程执行过程。
            result["transport"] = {"kind": self.name, "command": command,
                                   "argv": argv, "exit_code": proc.returncode}
        except subprocess.TimeoutExpired:
            result = failure("CLI 子进程执行超过 15 秒")
        except (ValueError, OSError):
            result = failure("CLI 调用失败，请检查命令参数与 Python 环境")
        result.setdefault("transport", {"kind": self.name, "command": command})
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result


class McpProvider:
    """MCP 客户端适配器：持有已完成初始化的会话，以及从服务发现的工具 schema。"""
    name = "mcp"

    def __init__(self, session, specs):
        self.session = session
        self._specs = specs

    def specs(self):
        return self._specs

    async def call(self, name, arguments):
        started = time.perf_counter()
        try:
            # 这是实际 MCP tools/call 请求，不是本地 dispatch 的别名。
            response = await self.session.call_tool(name, arguments, read_timeout_seconds=timedelta(seconds=15))
            # MCP content 可以有多种类型；本服务用 TextContent 承载统一结果的 JSON 文本。
            raw = "".join(block.text for block in response.content if block.type == "text")
            result = json.loads(raw)
            if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
                raise ValueError("MCP 返回格式错误")
            if response.isError:
                result["ok"] = False
                result["error"] = result.get("error") or "MCP 工具返回错误"
            result["transport"] = {"kind": self.name, "method": "tools/call",
                                   "server": "calculator-tools", "is_error": response.isError}
        except Exception as exc:
            result = {**failure(f"MCP 调用失败（{type(exc).__name__}），请检查工具参数和服务进程"),
                      "transport": {"kind": self.name, "method": "tools/call"}}
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result


@asynccontextmanager
async def open_provider(mode):
    """按模式打开执行器；async with 退出时释放 MCP 会话和 stdio 服务进程。

    每次计算独占一个 MCP 服务会话；CLI 则在每次运算时启动一个短生命周期子进程。
    """
    if mode == "function_call":
        yield FunctionCallProvider()
    elif mode == "cli":
        yield CliProvider()
    elif mode == "mcp":
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command=sys.executable,
            args=["-X", "utf8", str(ROOT / "calculator" / "mcp_server.py")], env=child_env())
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=15)) as session:
                # 先握手确认协议与能力，再动态发现工具；不能跳过初始化直接调用工具。
                await session.initialize()
                listed = await session.list_tools()
                # 将 MCP inputSchema 转成模型接口接受的 parameters，实际调用仍经 MCP 执行。
                specs = [{"type": "function", "function": {"name": item.name,
                         "description": item.description or "", "parameters": item.inputSchema}}
                         for item in listed.tools]
                yield McpProvider(session, specs)
    else:
        raise RuntimeError(f"不支持的调用方式：{mode}")
