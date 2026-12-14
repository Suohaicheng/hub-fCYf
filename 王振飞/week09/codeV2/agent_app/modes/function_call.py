"""进程内函数调用与无工具对照组。"""

import asyncio
from agent_app import tools

class FunctionProvider:
    name = "function_call"

    def openai_tools(self):
        return tools.openai_specs()

    async def call(self, name, args):
        return await asyncio.to_thread(tools.dispatch, name, args)


class NoToolProvider:
    name = "no_tools"

    def openai_tools(self):
        return []

    async def call(self, name, args):
        return {"ok": False, "error_type": "unknown_tool", "content": "没有可用工具"}


