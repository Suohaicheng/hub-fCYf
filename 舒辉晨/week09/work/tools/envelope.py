"""
把「工具实现」和「消息构造」缝在一起：六个工具返回同一形状的信封。

{ok, content, error_type, latency_ms, data}
  ok          布尔，循环据此判断该步是否成功
  content     给模型看的文本（由 messages.py 构造）
  error_type  exec_error / empty / timeout / None
  latency_ms  工具自身耗时（不含模型）
  data        给程序用的结构化字段，前端和评测可以拿它做精确判断

没有这一层，六个工具会各写一份「失败怎么措辞」，措辞一定飘。
"""

from . import messages


def ok(
    tag: str,
    headline: str,
    items=None,
    lines=None,
    source: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
    data=None,
    latency_ms: int = 0,
) -> dict:
    return {
        "ok": True,
        "content": messages.ok_block(tag, headline, items, lines, source, as_of, note),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": data,
    }


def empty(
    tag: str,
    what: str,
    reasons=None,
    next_steps=None,
    data=None,
    latency_ms: int = 0,
) -> dict:
    return {
        "ok": False,
        "content": messages.empty_block(tag, what, reasons, next_steps),
        "error_type": "empty",
        "latency_ms": latency_ms,
        "data": data,
    }


def fail(
    tag: str,
    reason: str,
    next_steps=None,
    kind: str = "exec_error",
    data=None,
    latency_ms: int = 0,
) -> dict:
    return {
        "ok": False,
        "content": messages.fail_block(tag, reason, next_steps),
        "error_type": kind,
        "latency_ms": latency_ms,
        "data": data,
    }


def param(
    tool: str,
    field: str,
    expected: str,
    got,
    example: str | None = None,
    latency_ms: int = 0,
) -> dict:
    return {
        "ok": False,
        "content": messages.param_block(tool, field, expected, got, example),
        "error_type": "exec_error",
        "latency_ms": latency_ms,
        "data": {"error": "invalid_param", "field": field},
    }
