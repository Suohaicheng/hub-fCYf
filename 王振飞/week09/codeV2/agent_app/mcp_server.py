"""独立 stdio MCP 工具服务。"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp.server.fastmcp import FastMCP
from agent_app.tools import dispatch

mcp = FastMCP("financial-event-tools")


def _call(name, args):
    return json.dumps(dispatch(name, args), ensure_ascii=False)


@mcp.tool()
async def extract_events(text: str, decoder: str = "linear") -> str:
    """用 week07 BERT 抽取金融公告中的事件、触发词和论元。"""
    # 模型首次加载会导入 PyTorch 并读取权重，不应阻塞 MCP 的事件循环。
    return await asyncio.to_thread(_call, "extract_events", {"text": text, "decoder": decoder})


@mcp.tool()
def get_event_schema(event_type: str = "") -> str:
    """查询允许的金融事件类型及角色。"""
    return _call("get_event_schema", {"event_type": event_type})


@mcp.tool()
def search_similar_events(query: str, k: int = 3) -> str:
    """在本地历史公告样本中做字符 BM25 词面检索。"""
    return _call("search_similar_events", {"query": query, "k": k})


@mcp.tool()
def compare_texts(a: str, b: str) -> str:
    """比较两段公告文字的词面重叠程度，不能证明同一事件。"""
    return _call("compare_texts", {"a": a, "b": b})


if __name__ == "__main__":
    # Windows 上在 MCP 事件循环启动后首次导入深度学习依赖可能卡在
    # NumPy/SciPy 的原生扩展初始化；先在主线程完成全部推理模块导入。
    from agent_app.tools import prepare_model_imports
    prepare_model_imports()
    mcp.run()
