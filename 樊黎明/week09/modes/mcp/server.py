"""
MCP Server：把同一套工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值就在这个文件里：工具不再是「写进 prompt 的一大段 schema」，
而是一个独立进程声明出来的能力清单。客户端连上来 `list_tools`，
就能自动发现这两个工具——加工具只需要改这个 server，Agent 侧一行不动。

一个必须讲清楚的限制：**MCP 的返回默认只有文本**。
Function Call 能带结构化的 ok / error_type，MCP 通道里只能塞进字符串。
所以这里把结果序列化成 JSON 字符串传出去，客户端再解析回来。
如果偷懒直接返回 content 文本，失败态信息就丢了——Agent 会把
「查不到」当成「查到了但没内容」，这正是要课上演示的坑。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools import registry  # noqa: E402

# 默认 INFO 会把每次请求都打到 stderr，跑演示时刷屏、淹没真正要看的结果。
# 演示场景不需要这个粒度。
import logging  # noqa: E402
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("touyan-tools")


def _wrap(name: str, args: dict) -> str:
    """统一包装：把 ok / error_type / content 一起序列化，避免失败态在协议层丢失。"""
    r = registry.dispatch(name, args)
    return json.dumps(
        {"ok": r.get("ok"), "error_type": r.get("error_type"), "content": r.get("content", "")},
        ensure_ascii=False,
    )


@mcp.tool()
def calculate(expression: str) -> str:
    """计算算术表达式（如 5+3），返回精确结果。"""
    return _wrap("calculate", {"expression": expression})


@mcp.tool()
def predict_similarity(sentence_a: str, sentence_b: str) -> str:
    """判断两段文本的语义相似度（0~1），并给出 0/1 判定。"""
    return _wrap("predict_similarity", {"sentence_a": sentence_a, "sentence_b": sentence_b})


if __name__ == "__main__":
    # 默认走 stdio：由客户端拉起进程、通过标准输入输出通信，不需要端口
    mcp.run()
