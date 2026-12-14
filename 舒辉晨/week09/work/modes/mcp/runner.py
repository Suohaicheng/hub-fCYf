"""
跨进程接法：连上工具服务端 -> list_tools 自动发现 -> 与另两种接法共用同一个循环。

和函数调用最大的区别不在「执行」，在「发现」：
工具清单不是本地写死的常量，而是连上去问服务端要的。
服务端加一个工具，客户端一行都不用改——这才是协议的价值。

代价是多一层：进程要启动、消息要序列化、失败要自己还原成 error_type。
所以这里的耗时明显比进程内高，但长驻服务可以把这个固定成本摊掉。
"""

import asyncio
import json
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SERVER = PROJECT_ROOT / "modes" / "mcp" / "server.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent  # noqa: E402

_ETYPE_RE = re.compile(r'"error_type"\s*:\s*"(exec_error|empty|timeout|budget)"')


class McpSession:
    """极简 stdio 客户端：发一行 JSON-RPC，收一行结果。"""

    def __init__(self, timeout: float = 60.0):
        self._timeout = timeout
        self._next_id = 0
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, str(SERVER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(PROJECT_ROOT),
            env=None,  # 继承父进程环境（这里没有需要隔离的变量，保持默认即可）
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._queue.put(json.loads(line))
            except json.JSONDecodeError:
                continue

    def _request(self, method: str, params: dict | None = None) -> dict:
        self._next_id += 1
        msg_id = self._next_id
        payload = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            payload["params"] = params

        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        while True:
            try:
                reply = self._queue.get(timeout=self._timeout)
            except queue.Empty:
                raise RuntimeError(f"等待 {method} 响应超时（{self._timeout:.0f}s）")

            # 跳过服务端主动发的通知（没有 id）
            if reply.get("id") != msg_id:
                continue
            if "error" in reply:
                err = reply["error"]
                raise RuntimeError(f"{method} 失败：{err.get('message')}")
            return reply.get("result") or {}

    def initialize(self) -> dict:
        result = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "work-agent", "version": "0.1.0"},
            },
        )
        # 按协议，握手后要发一条 initialized 通知（无 id，不期待回复）
        assert self._proc.stdin is not None
        self._proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        self._proc.stdin.flush()
        return result

    def list_tools(self) -> list[dict]:
        return (self._request("tools/list") or {}).get("tools") or []

    def call_tool(self, name: str, args: dict) -> dict:
        return self._request("tools/call", {"name": name, "arguments": args}) or {}

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass


def _mcp_tools_to_openai(mcp_tools: list[dict]) -> list[dict]:
    """MCP 的 inputSchema 本来就是 JSON Schema，和 function calling 同源，
    字段几乎一一对应——这一段正是「协议标准化」省下来的工作。"""
    out = []
    for tool in mcp_tools:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("inputSchema")
                    or {"type": "object", "properties": {}},
                },
            }
        )
    return out


class McpProvider:
    name = "mcp"

    def __init__(self, session: McpSession, tools: list[dict]):
        self._session = session
        self._tools = tools

    def openai_tools(self) -> list[dict]:
        return self._tools

    async def call(self, tool_name: str, args: dict) -> dict:
        # 必须自己掐表：协议响应里没有耗时字段，不测就没法做三种接法的延迟对比
        import time as _time

        t0 = _time.perf_counter()

        def elapsed() -> int:
            return int((_time.perf_counter() - t0) * 1000)

        try:
            res = self._session.call_tool(tool_name, args)
        except Exception as e:
            return {
                "ok": False,
                "content": f"【调用失败】跨进程调用出错：{type(e).__name__}: {e}。"
                           "下一步：重试一次；仍失败就改用其他工具或如实告知。",
                "error_type": "exec_error",
                "latency_ms": elapsed(),
            }

        text = ""
        for block in res.get("content") or []:
            if block.get("type") == "text":
                text += block.get("text", "")

        # 服务端把整个信封序列化在 text 里，解回来就能拿到 ok/error_type
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and "content" in payload:
                return {
                    "ok": bool(payload.get("ok")),
                    "content": payload.get("content", ""),
                    "error_type": payload.get("error_type"),
                    "latency_ms": elapsed(),
                }
        except (json.JSONDecodeError, TypeError):
            pass

        # 退回纯文本：能看出失败标记就还原类型
        match = _ETYPE_RE.search(text)
        if res.get("isError") or match:
            return {
                "ok": False,
                "content": text,
                "error_type": match.group(1) if match else "exec_error",
                "latency_ms": elapsed(),
            }

        return {"ok": True, "content": text, "error_type": None, "latency_ms": elapsed()}


def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    """同步入口：给命令行用。连接是每个问题一份，用完即关。"""
    session = McpSession()
    try:
        session.initialize()
        tools = _mcp_tools_to_openai(session.list_tools())
        provider = McpProvider(session, tools)
        return asyncio.run(run_agent(question, provider, max_steps=max_steps, emit=emit))
    finally:
        session.close()
