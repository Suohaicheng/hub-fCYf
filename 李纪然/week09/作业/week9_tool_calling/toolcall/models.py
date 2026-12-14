"""模型适配层：同一套 Agent 循环，既能驱动真实大模型，也能离线演示。

为什么要有一个“离线脚本规划器”
------------------------------
课堂/批改环境不一定有 API Key。没有 Key 时如果整个项目跑不起来，
就无法验证循环、工具 schema、错误回填这些真正要交的东西。
``ScriptedModel`` 用规则扮演模型：它**不是**大模型，也不假装是；
它的价值是让 harness 在没有网络时仍然可运行、可测试、可复现。
真实模型走 ``LLMModel``，接口完全一致。
"""

from __future__ import annotations

import ast
import json
import re
import warnings
from dataclasses import dataclass, field

from .llm import LLMClient
from .tools.calculator import normalize_expression
from .tools.units import supported_aliases
from .types import ToolCall


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})
    raw: dict | None = None


# --------------------------------------------------------------------------- 真实模型


class LLMModel:
    backend = "llm"

    def __init__(self, client: LLMClient):
        self.client = client
        self.name = client.model

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ModelReply:
        data = self.client.chat(messages, tools=tools)
        message = data.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):  # 少数网关返回分段 content
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        elif not isinstance(content, str):
            content = str(content or "")

        tool_calls: list[ToolCall] = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            function = raw_call.get("function") or {}
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments or {}, ensure_ascii=False)
            tool_calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{index + 1}"),
                    name=str(function.get("name") or ""),
                    arguments=arguments,
                )
            )

        # 兼容旧版 function_call 字段（部分本地模型仍会返回）
        legacy = message.get("function_call")
        if legacy and not tool_calls:
            arguments = legacy.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments or {}, ensure_ascii=False)
            tool_calls.append(
                ToolCall(id="call_legacy_1", name=str(legacy.get("name") or ""), arguments=arguments)
            )

        return ModelReply(content=content, tool_calls=tool_calls, usage=data.get("usage") or {},
                          raw=message)


# --------------------------------------------------------------------------- 离线模型

_TZ_HINTS = {
    "纽约": "America/New_York",
    "洛杉矶": "America/Los_Angeles",
    "旧金山": "America/Los_Angeles",
    "西雅图": "America/Los_Angeles",
    "芝加哥": "America/Chicago",
    "伦敦": "Europe/London",
    "巴黎": "Europe/Paris",
    "柏林": "Europe/Berlin",
    "莫斯科": "Europe/Moscow",
    "悉尼": "Australia/Sydney",
    "东京": "Asia/Tokyo",
    "首尔": "Asia/Seoul",
    "新加坡": "Asia/Singapore",
    "香港": "Asia/Hong_Kong",
    "台北": "Asia/Taipei",
    "北京": "Asia/Shanghai",
    "上海": "Asia/Shanghai",
    "中国": "Asia/Shanghai",
    "印度": "Asia/Kolkata",
    "迪拜": "Asia/Dubai",
}

_TIME_RE = re.compile(r"几点|什么时候|时间|日期|几号|星期|礼拜|周几")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*的\s*(\d+(?:\.\d+)?)\s*%")
_UNIT_TOKEN = "(?:" + "|".join(re.escape(a) for a in supported_aliases()) + ")"
_UNIT_RE = re.compile(
    rf"(?:把)?\s*(-?\d+(?:\.\d+)?)\s*({_UNIT_TOKEN})\s*"
    rf"(?:换算成|换算为|换成|转成|转为|等于|是|为|to|in|->|→)\s*(?:多少)?\s*({_UNIT_TOKEN})",
    re.IGNORECASE,
)
_MATH_RE = re.compile(r"[0-9A-Za-z_.+\-*/%^()\s]+")
_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}")
_FUNC_RE = re.compile(r"(?:sqrt|abs|round|min|max|log10|log|exp|floor|ceil)\s*\(")
_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


@dataclass
class _PlannedCall:
    tool: str
    args: dict
    thought: str


class ScriptedModel:
    """用规则模拟“模型决定调哪个工具”，只覆盖演示题的三类意图。

    它不处理开放域问题；遇到覆盖不到的问题会明确说明自己只是离线演示。
    """

    backend = "offline"
    name = "offline-scripted"

    HELP = (
        "当前是离线演示模式，没有接入大模型。我能演示三类工具：\n"
        "- calculator：(12.5+3)*4、2的10次方、100/7 保留两位小数\n"
        "- get_current_time：现在纽约几点？今天几号？\n"
        "- unit_convert：5 公里等于多少英里？30 摄氏度等于多少华氏度？\n"
        "配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后去掉 --offline，就能让真实模型自主决定调用工具。"
    )

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ModelReply:
        if not tools:  # 步数用尽后的收尾调用
            return ModelReply(content=self._compose(messages, forced=True))

        question = self._question(messages)
        plan = self._build_plan(question)
        executed = sum(len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant")

        if executed < len(plan):
            call = plan[executed]
            args = self._resolve_last(call.args, messages)
            if args is None:
                return ModelReply(content=self._compose(messages))
            return ModelReply(
                content=call.thought,
                tool_calls=[
                    ToolCall(
                        id=f"offline_call_{executed + 1}",
                        name=call.tool,
                        arguments=json.dumps(args, ensure_ascii=False),
                    )
                ],
            )

        return ModelReply(content=self._compose(messages))

    # ------------------------------------------------------------------ 规划
    def _build_plan(self, question: str) -> list[_PlannedCall]:
        q = normalize_expression(question)
        q = _PERCENT_RE.sub(lambda m: f"({m.group(1)}*{m.group(2)}/100)", q)
        plans: list[_PlannedCall] = []

        time_args = self._time_args(question)
        if time_args is not None:
            plans.append(_PlannedCall("get_current_time", time_args, "先查一下当前时间。"))

        unit_match = _UNIT_RE.search(q)
        unit_tail_start = 0
        if unit_match:
            plans.append(
                _PlannedCall(
                    "unit_convert",
                    {
                        "value": _to_number(unit_match.group(1)),
                        "from_unit": unit_match.group(2),
                        "to_unit": unit_match.group(3),
                    },
                    "这个单位换算交给工具，避免手算错。",
                )
            )
            unit_tail_start = unit_match.end()

        if unit_match:
            plans.extend(self._tail_calls(q[unit_tail_start:]))

        expr = _extract_expression(q)
        if expr:
            # 单位换算后面的“再乘以 2”是依赖上一步结果的，已经在 tail 里处理，
            # 这里只处理真正独立的表达式。
            if not (unit_match and unit_tail_start and _looks_like_tail_math(q[unit_tail_start:])):
                plans.append(_PlannedCall("calculator", {"expression": expr}, "这个计算交给 calculator。"))
                plans.extend(self._rounding_calls(q))

        return plans

    def _time_args(self, question: str) -> dict | None:
        if not _TIME_RE.search(question):
            return None
        timezone = "Asia/Shanghai"

        iana = re.search(r"\b([A-Za-z]+/[A-Za-z_]+)\b", question)
        fixed = re.search(r"\b(?:UTC|GMT)[+-]\d{1,2}(?::\d{2})?", question, re.IGNORECASE)
        if iana:
            timezone = iana.group(1)
        elif fixed:
            timezone = fixed.group(0)
        else:
            for hint, zone in sorted(_TZ_HINTS.items(), key=lambda item: len(item[0]), reverse=True):
                if hint in question:
                    timezone = zone
                    break
        return {"timezone": timezone}

    def _tail_calls(self, tail: str) -> list[_PlannedCall]:
        calls: list[_PlannedCall] = []
        for match in re.finditer(r"(?:再|然后|接着|结果|它)\s*([*/+\-])\s*(\d+(?:\.\d+)?)", tail):
            calls.append(
                _PlannedCall(
                    "calculator",
                    {"expression": f"{{last}}{match.group(1)}{match.group(2)}"},
                    "用上一步的换算结果继续计算。",
                )
            )
            break  # 演示场景只链一步；多步可以再扩展
        if not calls:
            multiple = re.search(r"(?:结果|它)的\s*(\d+(?:\.\d+)?)\s*倍", tail)
            if multiple:
                calls.append(
                    _PlannedCall(
                        "calculator",
                        {"expression": f"{{last}}*{multiple.group(1)}"},
                        "计算上一步结果的两倍。",
                    )
                )
        calls.extend(self._rounding_calls(tail))
        return calls

    def _rounding_calls(self, text: str) -> list[_PlannedCall]:
        digits = re.search(r"保留\s*(\d+|[零一二两三四五六七八九十])\s*位小数", text)
        if digits:
            count = _digit_value(digits.group(1))
            return [
                _PlannedCall(
                    "calculator",
                    {"expression": f"round({{last}}, {count})"},
                    "按用户要求保留小数位。",
                )
            ]
        if re.search(r"四舍五入到整数|取整到整数", text):
            return [
                _PlannedCall(
                    "calculator",
                    {"expression": "round({last}, 0)"},
                    "按用户要求取整。",
                )
            ]
        return []

    # ------------------------------------------------------------------ 执行辅助
    @staticmethod
    def _question(messages: list[dict]) -> str:
        for message in messages:
            if message.get("role") == "user":
                content = str(message.get("content") or "")
                if not content.startswith("（系统提示）"):
                    return content
        return ""

    @staticmethod
    def _resolve_last(args: dict, messages: list[dict]) -> dict | None:
        has_placeholder = any(isinstance(v, str) and "{last}" in v for v in args.values())
        if not has_placeholder:
            return args
        last = _last_number(messages)
        if last is None:
            return None
        return {
            key: value.replace("{last}", last) if isinstance(value, str) else value
            for key, value in args.items()
        }

    def _compose(self, messages: list[dict], forced: bool = False) -> str:
        tool_messages = [str(m.get("content") or "") for m in messages if m.get("role") == "tool"]
        if not tool_messages:
            if forced:
                return "（已达到最大工具调用步数，且没有拿到任何工具结果。）"
            return self.HELP

        failures = [content for content in tool_messages if content.startswith("工具调用失败")]
        successes = [content for content in tool_messages if not content.startswith("工具调用失败")]
        prefix = "（已达到最大工具调用步数，以下是已拿到的结果）\n" if forced else ""

        if failures:
            body = "\n".join(failures)
            return prefix + f"工具执行失败，我没有得到可靠结果。\n{body}\n请检查输入后重试。"
        if len(successes) == 1:
            return prefix + successes[0]

        lines = [_first_line(content) for content in successes]
        last = successes[-1]
        last_result = _result_of(last)
        if last_result is None:
            return prefix + "根据工具返回：\n" + "\n".join(f"- {line}" for line in lines)

        unit = _target_unit(successes[0])
        suffix = f" {unit}" if unit else ""
        return prefix + "；".join(lines) + f"\n最终结果：{last_result}{suffix}。"


# --------------------------------------------------------------------------- 工具函数


def _first_line(content: str) -> str:
    return content.splitlines()[0].strip()


def _result_of(content: str) -> str | None:
    head = content.split("（", 1)[0]
    match = re.search(r"=\s*([-+0-9.eE]+)", head)
    return match.group(1).rstrip(".") if match else None


def _target_unit(content: str) -> str | None:
    if not content.startswith("换算结果"):
        return None
    head = content.split("（", 1)[0]
    match = re.search(r"=\s*[-+0-9.eE]+\s*([^\s]+)$", head)
    return match.group(1) if match else None


def _digit_value(raw: str) -> int:
    if raw.isdigit():
        return int(raw)
    return _CN_DIGITS.get(raw, 2)


def _to_number(raw: str) -> int | float:
    value = float(raw)
    return int(value) if value.is_integer() and "." not in raw else value


def _extract_expression(text: str) -> str | None:
    """从自然语言里抠出数学表达式；抠不出返回 None。

    候选片段必须能被 ``ast.parse`` 解析，且有二元运算符或已知函数。
    这样 ``-5``、``2024-12-03`` 这类片段不会被误当成计算题。
    """
    candidates = sorted({match.strip() for match in _MATH_RE.findall(text)}, key=len, reverse=True)
    for candidate in candidates:
        if len(candidate) < 3 or not any(ch.isdigit() for ch in candidate):
            continue
        if _DATE_RE.search(candidate):
            continue
        has_binary = re.search(r"\d\s*(?:\*\*|[+\-*/%^])\s*[\d(]", candidate) or re.search(
            r"(?:pi|e|tau)\s*[+\-*/%^]", candidate
        )
        if not has_binary and not _FUNC_RE.search(candidate):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(candidate, mode="eval")
        except SyntaxError:
            continue
        return candidate
    return None


def _last_number(messages: list[dict]) -> str | None:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        content = str(message.get("content") or "")
        # 只取括号前的主结果，避免把“1 公里 = 0.621371 英里”的系数当成结果
        head = content.split("（", 1)[0]
        matches = re.findall(r"=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", head)
        if matches:
            return matches[-1]
    return None


def _looks_like_tail_math(tail: str) -> bool:
    return bool(re.search(r"(?:再|然后|接着|结果|它)\s*(?:[*/+\-]|\d+(?:\.\d+)?\s*倍)", tail))
