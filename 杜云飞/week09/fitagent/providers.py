"""三种接入方式的实现 —— 同一段循环，三种薄壳。

差异只有两处：工具清单从哪来、一次调用怎么送出去。
  Function Calling  29 行：schema 原样给，进程内 dispatch  → 最快、最稳
  CLI               ~60 行：只给一个 run_cli，起子进程 + 白名单 + 超时
  MCP               ~70 行：list_tools 自动发现，call 走 JSON-RPC

把差异关在这一层，前端与评测才能只写一遍。
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import tools
from .messages import fail_block, param_block

TOOLCLI = Path(__file__).resolve().parent / "toolcli.py"


# ================================================================ Function Calling
class FunctionCallProvider:
    """最短路径：一把 schema 丢给模型，调用就是一次进程内函数调用。"""

    name = "function_call"

    def __init__(self, only: list[str] | None = None):
        self._only = only        # 可只暴露部分工具，用来演示「删掉一个工具会怎么坏」

    def openai_tools(self) -> list[dict]:
        return tools.get_specs(self._only)

    async def call(self, tool_name: str, args: dict) -> dict:
        t0 = time.perf_counter()
        res = tools.dispatch(tool_name, args)
        res["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        return res


# ================================================================ CLI

# CLI 模式下，模型看到的工具只有一个：run_cli。
# 子命令、参数名、日期格式全写在这段 description 里，靠模型自己拼对 ——
# 没有类型检查，也没有必填校验。这正是「CLI 的教学价值」：
# 你会亲眼看到参数错是什么样。
CLI_TOOL_SPEC = [{
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "执行一条健康数据工具命令，返回命令输出。可用子命令如下：\n"
            "  daily   --date <YYYY-MM-DD>                                查某一天的体征快照\n"
            "  range   --start <YYYY-MM-DD> --end <YYYY-MM-DD> [--limit N] 查一段时间的体征记录\n"
            "  workout --start <YYYY-MM-DD> --end <YYYY-MM-DD> [--limit N] 查一段时间的运动记录\n"
            "  stats   --start <YYYY-MM-DD> --end <YYYY-MM-DD> --metric <指标> --op <算子> 区间统计（mean/sum/min/max/delta）\n"
            "  bmi     --height <厘米> --weight <千克>                       计算 BMI\n"
            "  gap     --intake <千卡> --burn <千卡>                         计算热量缺口\n"
            "  food    --keyword <食物名> [--limit N]                        查食物热量\n"
            "只支持以上七种子命令，一次只能写一条命令；"
            "不支持管道、重定向、&& 与其他 shell 语法。日期必须是 YYYY-MM-DD。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string",
                            "description": "完整的一条命令，例如 `range --start 2026-11-01 --end 2026-11-30`"},
            },
            "required": ["command"],
        },
    },
}]

ALLOWED_SUBCOMMANDS = {"daily", "range", "workout", "stats", "bmi", "gap", "food"}


class CliProvider:
    """工具已经是机器上的一个命令时的接法。

    打开管道 = 打开 shell：`|` 能进来，`>`、`&&`、`$(...)` 就都跟着进来了。
    白名单只能管住第一个词，管不住管道后面接了什么。
    所以本实现刻意**关掉**管道：shlex 拆参 + shell=False + 一次只做一件事，
    多步组合交给 Agent 循环（两次调用），代价是多一轮往返。
    """

    name = "cli"

    def openai_tools(self) -> list[dict]:
        return CLI_TOOL_SPEC

    async def call(self, tool_name: str, args: dict) -> dict:
        t0 = time.perf_counter()
        raw = str((args or {}).get("command") or "").strip()
        try:
            argv = shlex.split(raw)          # 先拆成参数列表，绝不把整串交给 shell
        except ValueError as e:
            return {"ok": False, "error_type": "param_error", "latency_ms": 0,
                    "content": param_block("run_cli", "command", "可被 shell 正常拆分的命令",
                                           raw, example="daily --date 2026-12-09")}

        sub = argv[0] if argv else ""
        if sub not in ALLOWED_SUBCOMMANDS:
            # 不在白名单：直接拒绝，根本不进子进程
            return {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                    "content": fail_block(
                        "命令行", f"命令被拒绝：`{sub}` 不在白名单内",
                        [f"可用子命令：{'、'.join(sorted(ALLOWED_SUBCOMMANDS))}",
                         "只支持单条命令，不要使用管道或组合语法"])}

        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],
                capture_output=True, text=True, encoding="utf-8",
                timeout=45, shell=False,          # ← 闸门 2：不走 shell
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error_type": "timeout", "latency_ms": 45_000,
                    "content": fail_block("命令行", "命令执行超时（超过 45 秒）",
                                          ["重试一次；仍超时就换用其他子命令"])}

        latency = int((time.perf_counter() - t0) * 1000)
        out = (proc.stdout or "").strip()
        if not out:
            err = (proc.stderr or "").strip().splitlines()
            return {"ok": False, "error_type": "exec_error", "latency_ms": latency,
                    "content": fail_block("命令行", "命令没有输出"
                                                     + (f"（{err[-1]}）" if err else ""),
                                          ["重试一次；检查参数是否合法"])}
        try:
            res = json.loads(out.splitlines()[-1])   # 子进程只输出一行 JSON
        except json.JSONDecodeError:
            return {"ok": False, "error_type": "exec_error", "latency_ms": latency,
                    "content": fail_block("命令行", "命令输出不是合法 JSON",
                                          ["重试一次；仍失败就换用其他工具"])}
        res["latency_ms"] = latency
        return res


# ================================================================ MCP


class McpProvider:
    """工具在别人手里、运行时才发现时的接法。

    与前两种的本质差别：工具集合是「运行期」问出来的，不是编译期写死的。
    """

    name = "mcp"

    def __init__(self, session, openai_schema: list[dict]):
        self._session = session
        self._schema = openai_schema

    def openai_tools(self) -> list[dict]:
        return self._schema

    async def call(self, tool_name: str, args: dict) -> dict:
        import time as _t
        t0 = _t.perf_counter()
        try:
            result = await self._session.call_tool(tool_name, arguments=args or {})
        except Exception as e:
            return {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                    "content": fail_block("MCP", f"协议层调用失败（{type(e).__name__}: {e}）",
                                          ["重试一次；仍失败就换用其他工具"])}

        latency = int((_t.perf_counter() - t0) * 1000)
        text = ""
        for item in getattr(result, "content", []) or []:
            text += getattr(item, "text", "") or ""
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and "ok" in payload:
                payload["latency_ms"] = latency
                return payload
        except json.JSONDecodeError:
            pass
        # 拿不到结构化字段就退化成「整段当 content」—— 失败态会丢，这是 MCP 的经典坑
        return {"ok": not getattr(result, "isError", False), "error_type": None,
                "content": text, "latency_ms": latency, "data": None}


def mcp_tools_to_openai(listed_tools) -> list[dict]:
    """MCP 的 inputSchema 与 OpenAI tools 本来就是同一套 JSON Schema，字段几乎一一对应。

    这段转换就是「协议标准化」的全部意义：换一个 server = 换一批能力，Agent 侧零改动。
    """
    out = []
    for t in listed_tools:
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": (t.description or "")[:1024],
                "parameters": t.inputSchema or {"type": "object", "properties": {}},
            },
        })
    return out


# ================================================================ MCP 客户端会话
from contextlib import asynccontextmanager   # noqa: E402


@asynccontextmanager
async def mcp_session():
    """连上 MCP server：initialize → list_tools → 交出一个 McpProvider。

    三处代码对应「工具从哪来」这件事：
      Function Call  registry.get_specs()     本进程里写死的
      CLI            prompt 里的那段文字       也是写死的
      MCP            session.list_tools()      运行时问出来的
    前两种是「编译期」的工具集合，MCP 是「运行期」的能力发现 ——
    这是它唯一但关键的结构优势。
    """
    import os
    from pathlib import Path as _P

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from . import config

    env = dict(os.environ)                 # 坑 2 的修法：默认只给「安全子集」，必须显式传
    env["PYTHONIOENCODING"] = "utf-8"      # Windows 下 stdio 中文不乱码
    env["PYTHONPATH"] = str(config.ROOT)

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "fitagent.mcp_server"],
        cwd=str(config.ROOT),
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()          # 自动发现：工具不再写进 prompt
            yield session, mcp_tools_to_openai(listed.tools)
