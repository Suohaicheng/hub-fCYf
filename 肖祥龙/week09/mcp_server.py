"""通过 stdio 发布文本匹配 MCP 工具。"""

import sys

from anyio import to_thread
from mcp.server.fastmcp import FastMCP

from matching import TOOL_DESCRIPTION, TOOL_NAME, MatchResult, import_model_dependencies, match_texts

server = FastMCP("week09-text-matching", log_level="WARNING")


@server.tool(name=TOOL_NAME, description=TOOL_DESCRIPTION, structured_output=True)
async def match_texts_tool(sentence1: str, sentence2: str) -> MatchResult:
    return await to_thread.run_sync(match_texts, sentence1, sentence2)


if __name__ == "__main__":
    if sys.platform == "win32":
        # Windows 下需先初始化 PyTorch 和 BERT 的本地扩展，再启动 SDK 的 stdio 读线程。
        try:
            import_model_dependencies()
        except Exception as exc:
            print(f"MCP 推理依赖初始化失败：{exc}", file=sys.stderr)
            raise SystemExit(1) from exc
    server.run(transport="stdio")
