"""统一入口：选一个 Provider，跑同一条循环。

三种接法的入口长得一模一样，只有 make_provider() 不同 ——
这就是「接入方式是一层薄壳」的实证。
"""
from __future__ import annotations

from .loop import Emit, NoToolProvider, run_agent
from .providers import (CliProvider, FunctionCallProvider, McpProvider,
                        mcp_session)
from .trajectory import Trajectory

MODES = ("function_call", "cli", "mcp", "no_tools")


async def ask(question: str, mode: str = "function_call", *,
              max_steps: int = 8, emit: Emit | None = None) -> Trajectory:
    """跑一个问题。MCP 要先建会话，其余直接跑。"""
    if mode == "no_tools":
        return await run_agent(question, NoToolProvider(), max_steps=max_steps, emit=emit)
    if mode == "function_call":
        return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit)
    if mode == "cli":
        return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
    if mode == "mcp":
        async with mcp_session() as (session, schema):
            provider = McpProvider(session, schema)
            return await run_agent(question, provider, max_steps=max_steps, emit=emit)
    raise ValueError(f"未知模式 {mode!r}，可选：{', '.join(MODES)}")
