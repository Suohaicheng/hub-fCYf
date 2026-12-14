"""独立 MCP 进程接入。"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class McpProvider:
    name = "mcp"

    def __init__(self, session, schemas):
        self.session = session
        self.schemas = schemas

    def openai_tools(self):
        return self.schemas

    async def call(self, name, args):
        started = time.perf_counter()
        try:
            response = await asyncio.wait_for(self.session.call_tool(name, args), timeout=120)
            content = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
            result = json.loads(content)
            if not isinstance(result, dict) or "ok" not in result:
                raise ValueError("MCP 未返回工具结果对象")
            result["latency_ms"] = round((time.perf_counter() - started) * 1000)
            return result
        except asyncio.TimeoutError:
            return {"ok": False, "error_type": "timeout",
                    "content": "MCP 工具执行超过 120 秒；请检查 BERT 权重加载和运行环境"}
        except Exception as exc:
            return {"ok": False, "error_type": "exec_error", "content": f"MCP 调用失败：{type(exc).__name__}: {exc}"}


async def run_mcp(question, *, max_steps=6, emit=None, model_chat=None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from agent_app.harness import run_agent

    params = StdioServerParameters(command=sys.executable,
        args=[str(ROOT / "agent_app" / "mcp_server.py")], env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            specs = [{"type": "function", "function": {"name": item.name,
                "description": item.description or "", "parameters": item.inputSchema}}
                for item in listed.tools]
            return await run_agent(question, McpProvider(session, specs),
                                   max_steps=max_steps, emit=emit, model_chat=model_chat)


