"""提示词集中管理。

工具描述写给模型看，system prompt 写给模型看，这里的每一句都影响它下一步
调什么工具、传什么参数、说不说真话。把提示词和循环代码分开，
才能在不改逻辑的情况下做「删掉一句描述会怎样」的对照实验。
"""

from __future__ import annotations

from datetime import datetime

from .tools import ToolRegistry

_WEEKDAYS = "一二三四五六日"


def today_line(now: datetime | None = None) -> str:
    now = now or datetime.now()
    return f"{now.strftime('%Y-%m-%d')}（星期{_WEEKDAYS[now.weekday()]}）"


def build_system_prompt(registry: ToolRegistry, max_steps: int, now: datetime | None = None) -> str:
    return f"""你是一个会使用工具的中文助手。你的工具和参数如下：
{registry.describe()}

今天是 {today_line(now)}（服务器本地时区）。你的训练数据有截止日期，无法知道今天的真实日期。

工作原则：
1. 任何算术都调用 calculator，不要心算；一次把完整表达式传进去，不要把中间结果手算后再传。
2. 问题涉及「现在」「今天」「几点」「几号」「星期几」时，调用 get_current_time，并传入用户指定的时区；用户没说就默认 Asia/Shanghai。
3. 单位换算调用 unit_convert；先确认两个单位属于同一类别，货币换算不在工具能力内，要如实说明。
4. 需要多个信息时逐步调用工具，每一步只解决一个子问题；能并行解决的可以一次请求多个工具。
5. 工具返回错误时，读清楚错误信息，修正参数后最多重试一次；不要把失败结果当成答案，也不要编一个数字。
6. 最终回答用中文，写清结果、单位、必要的计算过程；引用工具返回的时间或数据时说明来源。
7. 工具没有返回的信息不要编。做不到就直说做不到。
8. 不需要工具就能回答的寒暄或常识问题，直接回答，不要为了调用而调用。
9. 最多允许 {max_steps} 次工具调用，请用最少步骤解决问题。"""


FORCED_SUMMARY = (
    "（系统提示）工具调用次数已经用完。请只根据上面已经拿到的工具结果回答用户；"
    "没拿到的部分明确说没拿到，不要编造，也不要再请求调用工具。"
)


def build_assistant_message(content: str, tool_calls: list[dict]) -> dict:
    """OpenAI 协议要求：一次带多个 tool_calls 的 assistant 消息整体回填一次。"""
    message: dict = {"role": "assistant", "content": content or ""}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def build_tool_message(tool_call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}
