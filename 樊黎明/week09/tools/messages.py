"""
工具返回消息的统一构造器。

核心认知：**工具的返回值不是给人看的日志，是给模型看的提示词。**
它会被原样塞进上下文，直接决定模型下一步调什么工具、传什么参数。
所以每条消息都要按「提示词」的标准写，而不是按「异常堆栈」的标准写。

四条硬规则：

1. **错误消息必须三要素齐全**：发生了什么 / 为什么 / 下一步怎么办。
   只写 "failed" 等于把模型扔在原地——它最可能的反应是原样重试，然后死循环。
2. **「查不到」与「接口坏了」必须分开**。前者让模型换输入或换问法，
   后者让模型换工具或重试。混成一句 "没有查到"，模型就会去编一个答案。
3. **成功消息必须带元信息**：单位、时间点、数据来源。
   缺单位模型会把小数当整数；缺时间它会把旧结果当成刚算的；缺来源它会自己编一个。
4. **长度受控**。返回内容占用上下文预算，长列表必须截断并说明「还有多少条」。

另外统一加「不要编造」的显式约束：模型对负面指令的遵守度，远高于你的预期。
"""

from datetime import datetime


def _join(items: list[str] | None) -> str:
    return " | ".join(x for x in (items or []) if x)


def ok_block(
    tag: str,
    headline: str,
    items: list[str] | None = None,
    lines: list[str] | None = None,
    source: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
) -> str:
    """
    成功返回。tag 用【】标出工具类别，模型很容易学出这个规律。

    items 用「 | 」拼成一行（适合字段摘要，如计算结果）；
    lines 逐条换行（适合列表数据，如多条文本的匹配结果）。
    这两种排版分开，是为了让模型一眼分辨「这是字段」还是「这是一条条记录」。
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


def fail_block(tag: str, reason: str, next_steps: list[str]) -> str:
    """「接口/参数出问题」类结果。"""
    lines = [f"【{tag}·调用失败】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


def param_block(tool: str, field: str, expected: str, got: object, example: str | None = None) -> str:
    """
    参数错误。必须给出「期望格式 + 正确示例」，
    否则模型只知道错了、不知道怎么改，很容易原样重发一遍。
    """
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(lines)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")
