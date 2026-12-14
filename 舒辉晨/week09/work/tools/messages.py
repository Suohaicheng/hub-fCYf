"""
工具返回消息的统一构造器。

核心认知：**工具的返回值不是给人看的日志，是给模型看的提示词。**
它会被原样拼进上下文，直接决定模型下一步做什么、传什么参数、说不说真话。

四条硬规则：
1. 错误消息三要素：发生了什么 / 为什么 / 下一步怎么办；
2. 「查不到」（empty）与「接口坏了」（exec_error）必须分开措辞，
   否则模型会把「没这个数据」当成「系统故障」，反复重试或干脆编一个；
3. 成功消息必带 单位 / 时间 / 来源，缺一样模型就自己补，而它补的往往是错的；
4. 长列表必须截断并说明「共多少条」，否则模型会以为这就是全部。

另外：错误消息里的「下一步」要给出**具体写法示例**。只说「格式错了」
等于让模型猜，它最常见的反应是原样重发一遍。
"""

import os
from datetime import datetime


def style() -> str:
    """错误措辞档位：terse / plain / full（默认）。用环境变量切，便于做对照。"""
    return (os.getenv("MESSAGE_STYLE") or "full").strip().lower()


def _shrink(tag: str, headline: str):
    """terse / plain 两档的退路；返回 None 表示按 full 档正常输出。"""
    mode = style()
    if mode == "terse":
        return f"【{tag}】查询失败"
    if mode == "plain":
        return f"【{tag}】{headline}"
    return None


def _join(items) -> str:
    return " | ".join(x for x in (items or []) if x)


def ok_block(
    tag: str,
    headline: str,
    items=None,
    lines=None,
    source: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
) -> str:
    """
    成功返回。tag 用【】标出工具类别，模型很容易学出这个规律。

    items 用「 | 」拼一行（字段摘要，如「气温 7.8℃ | 湿度 70%」）；
    lines 逐条换行（一条条记录，如待办、逐日预报）。
    两种排版分开，模型才能一眼分辨「这是字段」还是「这是记录」。
    """
    out = [f"【{tag}】{headline}"]
    detail = _join(items)
    if detail:
        out.append(detail)
    if lines:
        out.extend(str(x) for x in lines)

    meta = []
    if source:
        meta.append(f"来源：{source}")
    if as_of:
        meta.append(f"时间：{as_of}")
    if meta:
        out.append(" · ".join(meta))
    if note:
        out.append(note)
    return "\n".join(out)


def empty_block(tag: str, what: str, reasons=None, next_steps=None) -> str:
    """「接口正常但没有这个数据」。关键是说清「这不是故障」。"""
    short = _shrink(tag, f"没有查到 {what}")
    if short is not None:
        return short
    lines = [f"【{tag}·暂无数据】没有查到 {what}。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    if next_steps:
        lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：查不到就是查不到，不要用记忆或推测补一个结果。")
    return "\n".join(lines)


def fail_block(tag: str, reason: str, next_steps=None) -> str:
    """「接口/进程出问题」。必须与 empty 明确区分。"""
    short = _shrink(tag, reason)
    if short is not None:
        return short
    lines = [f"【{tag}·调用失败】{reason}"]
    if next_steps:
        lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


def param_block(
    tool: str,
    field: str,
    expected: str,
    got: object,
    example: str | None = None,
) -> str:
    """参数不合法。必须给「期望格式 + 正确示例」，否则模型只会原样重发。"""
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次，不要原样重复上次的参数。")
    return "\n".join(lines)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def num(value, nd: int = 2) -> str:
    """
    数值格式化。刻意不加千分位逗号：
    模型抄写「1,455.00」容易漏位，抄成「145500」就成了编造数字。
    """
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return str(value)


def sig(value, digits: int = 6) -> str:
    """单位换算用：保留有效数字并去掉多余的 0（1 km -> 1000 而不是 1000.000000）。"""
    try:
        text = f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)
    if "e" in text or "E" in text:
        return text
    return text.rstrip("0").rstrip(".") if "." in text else text


def truncate_list(rows, limit: int):
    """截断长列表，并明确告知总数。不说，模型就会得出「一共只有 N 条」的结论。"""
    rows = list(rows)
    if len(rows) <= limit:
        return rows, ""
    return rows[:limit], f"（仅显示前 {limit} 条，共 {len(rows)} 条）"
