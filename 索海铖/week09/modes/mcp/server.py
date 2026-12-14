"""
MCP Server：把同一套工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值就在这个文件里：工具不再是「写进 prompt 的一大段 schema」，
而是一个独立进程声明出来的能力清单。客户端连上来 `list_tools`，
就能自动发现这六个工具——加工具只需要改这个 server，Agent 侧一行不动。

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

# 默认 INFO 会把每次请求都打到 stderr，跑评测时刷屏、淹没真正要看的结果。
# 演示和评测都不需要这个粒度。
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
def get_stock_quote(symbol: str | int) -> str:
    """查询 A 股实时行情快照（现价、今开、昨收、最高、最低、成交额）。"""
    # symbol 用 str | int：FastMCP 会对字符串参数做 JSON 预解析（pre_parse_json），
    # "600519" 这种纯数字字符串会被 json.loads 变成 int，再撞 str 类型校验直接报错。
    return _wrap("get_stock_quote", {"symbol": str(symbol)})


@mcp.tool()
def get_stock_kline(symbol: str | int, start: str, end: str) -> str:
    """查询 A 股历史日线。start/end 格式 YYYY-MM-DD。"""
    return _wrap("get_stock_kline", {"symbol": str(symbol), "start": start, "end": end})


@mcp.tool()
def search_news(keyword: str, limit: int = 5) -> str:
    """搜索财经新闻，返回标题、日期与摘要。"""
    return _wrap("search_news", {"keyword": keyword, "limit": limit})


@mcp.tool()
def get_company_profile(company: str) -> str:
    """获取公司基本介绍（主营业务、行业背景）。"""
    return _wrap("get_company_profile", {"company": company})


@mcp.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """按最新汇率换算货币金额，币种用 3 位代码（CNY / USD）。"""
    return _wrap("convert_currency", {
        "amount": amount, "from_currency": from_currency, "to_currency": to_currency,
    })


@mcp.tool()
def list_announcements(company: str, limit: int = 5) -> str:
    """列出公司年报公告的标题与披露日期（拿不到正文）。"""
    return _wrap("list_announcements", {"company": company, "limit": limit})

@mcp.tool()
def calculate(expression: str | int | float) -> str:
    """计算数学表达式（四则运算、括号、幂、取余），返回计算结果。"""
    # 纯数字表达式（如 "42"）会被 FastMCP 的 pre_parse_json 变成 int/float，
    # 与 get_stock_quote 的 symbol 是同一个坑：声明联合类型再统一转回字符串。
    return _wrap("calculate", {"expression": str(expression)})


if __name__ == "__main__":
    # Windows 下管道/控制台默认按 ANSI 代码页（如 GBK）编码，而 MCP 规范要求
    # stdio 上的 JSON-RPC 必须是 UTF-8。不改的话，带中文的工具描述序列化后
    # 是 GBK 字节，客户端（默认 strict utf-8）会在 list_tools 阶段直接
    # UnicodeDecodeError。必须在 mcp.run() 之前改——stdio_server 随后
    # 才会 wrap sys.stdin / sys.stdout，会沿用这里的编码。
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")

    # 默认走 stdio：由客户端拉起进程、通过标准输入输出通信，不需要端口
    mcp.run()
