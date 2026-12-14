"""为三个工具通道选择 Provider，共用同一条 Agent 循环。"""

from agent_app.harness import run_agent
from .cli import CliProvider
from .function_call import FunctionProvider, NoToolProvider
from .mcp import McpProvider, run_mcp


async def run_mode(question, mode="function_call", *, max_steps=6, emit=None, model_chat=None):
    if mode == "mcp":
        return await run_mcp(question, max_steps=max_steps, emit=emit, model_chat=model_chat)
    providers = {"function_call": FunctionProvider, "cli": CliProvider, "no_tools": NoToolProvider}
    if mode not in providers:
        raise ValueError("mode 必须是 function_call、cli 或 mcp")
    return await run_agent(question, providers[mode](), max_steps=max_steps, emit=emit, model_chat=model_chat)
