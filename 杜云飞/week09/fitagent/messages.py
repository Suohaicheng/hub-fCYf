"""工具返回消息的构造器 —— 本作业最核心的一段。

核心认知：**工具的返回值不是日志，是提示词。**
它每一轮都会被原样拼进上下文，直接决定模型下一步调什么、传什么、说不说真话。
所以每条消息都按「提示词」写，而不是按「异常堆栈」写。

四条硬规则（违反哪一条，模型就在哪一步出错）：
  1. 错误消息三要素齐全：发生了什么 / 为什么 / 下一步怎么办。
  2. 「查不到」与「接口坏了」必须分开 —— 前者换实体，后者换工具或重试。
  3. 成功消息必须带元信息：单位、时间点、数据来源。
  4. 长度受控：长列表截断并说明「还有多少条」。

外加一条软规则：在失败消息后面紧贴一句「不要编造」。
模型对负面指令的遵守度比想象中高，但位置很关键 —— 隔远了就失效。
"""
from __future__ import annotations

import os
from datetime import datetime

# ---------------------------------------------------------------- 内部小工具


def _join(items: list[str] | None) -> str:
    """把非空片段用「 | 」拼成一行。"""
    return " | ".join(x for x in (items or []) if x)


def style() -> str:
    """错误消息档位：terse / plain / full（默认）。

    做成开关而不是改代码，是为了「业务逻辑一行不动、只换措辞」
    这件事可以量化复跑 —— 这正是实验 E1 要证明的东西。
    """
    return (os.getenv("MESSAGE_STYLE", "full") or "full").strip().lower()


def _shrink(tag: str, headline: str) -> str | None:
    """terse / plain 两档的退路；返回 None 表示按 full 档正常输出。"""
    mode = style()
    if mode == "terse":
        # 最差写法：没有原因、没有下一步。模型只能猜，最常见的反应是原样重发。
        return f"【{tag}】查询失败"
    if mode == "plain":
        # 中等写法：说清了结论，但没给下一步，也没提醒不要编造。
        return f"【{tag}】{headline}"
    return None


# ---------------------------------------------------------------- 四个构造器


def ok_block(tag: str, headline: str, items: list[str] | None = None,
             lines: list[str] | None = None, source: str | None = None,
             as_of: str | None = None, note: str | None = None) -> str:
    """成功返回：标签 + 结论 + 字段摘要/列表 + 「来源·时间」 + 备注。

    items 用「 | 」拼一行（字段摘要）；lines 逐条换行（列表记录）。
    两种排版分开，是为了让模型一眼分辨「这是字段」还是「这是一条条记录」。
    """
    out = [f"【{tag}】{headline}"]
    detail = _join(items)
    if detail:
        out.append(detail)
    if lines:
        out.extend(lines)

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


def empty_block(tag: str, what: str, reasons: list[str],
                next_steps: list[str]) -> str:
    """「查不到」：这不是故障。关键措辞就在这里，否则模型会反复重试或干脆编一个数。"""
    short = _shrink(tag, f"没有查到 {what}")
    if short is not None:
        return short

    lines = [f"【{tag}·暂无数据】没有查到 {what}。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：查不到就是查不到，不要用记忆或推测补一个数字。")
    return "\n".join(lines)


def fail_block(tag: str, reason: str, next_steps: list[str]) -> str:
    """「接口/参数坏了」：和 empty 明确分开。"""
    short = _shrink(tag, reason)
    if short is not None:
        return short

    lines = [f"【{tag}·调用失败】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


def param_block(tool: str, field: str, expected: str, got: object,
                example: str | None = None) -> str:
    """参数错误：期望什么 + 收到什么 + 正确写法示例。

    「正确示例」那一行是唯一能直接降低重试次数的东西 ——
    只说「格式错了」，模型会以为是自己没发出去，于是原样再发一遍。
    """
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(lines)


# ---------------------------------------------------------------- 格式化小工具


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def num(v: object, nd: int = 2) -> str:
    """数值格式化。

    刻意不用千分位逗号：模型抄写带逗号的数字容易漏位或多写，
    而抄错的数字在溯源环节会被判成编造。
    """
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def truncate_list(rows: list, limit: int) -> tuple[list, str]:
    """截断长列表并明确告知总数。

    不交代总数的后果：模型会以为这就是全部，然后得出「一共只有 3 天」的结论。
    """
    if len(rows) <= limit:
        return rows, ""
    return rows[:limit], f"（仅显示前 {limit} 条，共 {len(rows)} 条）"
