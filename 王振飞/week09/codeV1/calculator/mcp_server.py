"""独立 MCP 工具服务，由客户端通过标准输入/输出通信。

stdout 专门传输 MCP 协议消息，不能使用 print 输出调试信息，否则会破坏通信。
本进程只发现并执行运算工具，不调用模型，也不需要模型 API Key。
"""
import asyncio
import json
import sys
from pathlib import Path

# 客户端通过脚本绝对路径启动本文件；显式加入项目根目录，确保可以导入 calculator 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from calculator.tools import dispatch, tool_specs

server = Server("calculator-tools")


@server.list_tools()
async def list_tools():
    """处理 tools/list：将统一工具注册表转换为 MCP Tool，供客户端动态发现。"""
    return [types.Tool(name=spec["function"]["name"],
                       description=spec["function"]["description"],
                       inputSchema=spec["function"]["parameters"]) for spec in tool_specs()]


# 统一交给 dispatch 校验，避免 MCP 与直接调用/CLI 对同一错误返回不同格式。
@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    """处理 tools/call：执行运算，把统一结果装入 MCP 文本内容并设置错误标记。"""
    result = dispatch(name, arguments)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False, allow_nan=False))],
        isError=not result["ok"])


async def main():
    """打开 stdio 通道；Server 负责握手和请求路由，连接结束后退出。"""
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
