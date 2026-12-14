"""工具注册表：schema、参数校验、统一执行入口。

设计要点
--------
1. 一处定义，多处复用：模型看到的 JSON Schema、CLI 的 --list-tools、
   评测里的期望工具名，都从同一份 ``Tool`` 对象来，避免三处漂移。
2. 工具永远不抛异常：任何失败都变成结构化的 ``ToolResult``，
   让循环能继续，也让模型有机会读着错误信息修正参数。
3. 参数校验先于执行：模型常见的「数字写成字符串」「少传必填项」
   会在进入业务代码前被拦住，并返回可操作的修正提示。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from ..types import ToolResult


class ToolError(ValueError):
    """工具内部可预期的业务失败（除零、单位不匹配、时区不存在……）。"""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., ToolResult]
    example: str = ""

    def openai_spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "number":
        # bool 是 int 的子类，必须显式排除，否则 true 会被当成 1
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    return True


def validate_arguments(spec: dict, args: dict) -> list[str]:
    """按 JSON Schema 的最小子集校验，返回人类可读的错误列表。"""
    errors: list[str] = []
    if not isinstance(args, dict):
        return [f"参数必须是一个 JSON 对象，收到的是 {type(args).__name__}"]

    properties = spec.get("properties", {}) or {}
    required = spec.get("required", []) or []

    for key in required:
        if key not in args:
            errors.append(f"缺少必填参数 `{key}`")

    for key, value in args.items():
        if key not in properties:
            allowed = "、".join(properties.keys()) or "（无）"
            errors.append(f"不认识的参数 `{key}`；本工具只接受：{allowed}")
            continue

        rule = properties[key]
        expected = rule.get("type")
        if expected and not _type_ok(value, expected):
            hint = ""
            if expected == "number" and isinstance(value, str):
                hint = f"；应传数字 {value}，而不是字符串 \"{value}\""
            errors.append(
                f"参数 `{key}` 应为 {expected}，收到 {type(value).__name__}（{value!r}）{hint}"
            )
            continue

        if "enum" in rule and value not in rule["enum"]:
            errors.append(f"参数 `{key}` 只能是：{'、'.join(map(str, rule['enum']))}")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                errors.append(f"参数 `{key}` 必须是有限数字，不能是 NaN / Infinity")
                continue
            if "minimum" in rule and value < rule["minimum"]:
                errors.append(f"参数 `{key}` 不能小于 {rule['minimum']}，收到 {value}")
            if "maximum" in rule and value > rule["maximum"]:
                errors.append(f"参数 `{key}` 不能大于 {rule['maximum']}，收到 {value}")

    return errors


class ToolRegistry:
    def __init__(self, tools: list[Tool], max_content_chars: int = 6000):
        self.tools = tools
        self.max_content_chars = max_content_chars
        self._by_name = {tool.name: tool for tool in tools}
        if len(self._by_name) != len(self.tools):
            raise ValueError("工具名重复")

    # ------------------------------------------------------------------ 查询
    def names(self) -> list[str]:
        return [tool.name for tool in self.tools]

    def get(self, name: str) -> Tool | None:
        return self._by_name.get(name)

    def openai_schema(self) -> list[dict]:
        return [tool.openai_spec() for tool in self.tools]

    def describe(self) -> str:
        """给 --list-tools 和 system prompt 用的紧凑清单。"""
        lines = []
        for tool in self.tools:
            params = tool.parameters.get("properties", {})
            required = set(tool.parameters.get("required", []))
            sig = ", ".join(
                f"{key}{'' if key in required else '?'}: {rule.get('type', 'any')}"
                for key, rule in params.items()
            )
            lines.append(f"- {tool.name}({sig})：{tool.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ 执行
    def call(self, name: str, args: dict) -> ToolResult:
        started = time.perf_counter()
        tool = self._by_name.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                error_type="unknown_tool",
                content=(
                    f"工具调用失败：没有名为 `{name}` 的工具。可用工具：{'、'.join(self.names())}。"
                    "请从可用工具中选择；如果确实不需要工具，就直接回答用户。"
                ),
            )

        if not isinstance(args, dict):
            return ToolResult(
                ok=False,
                error_type="bad_arguments",
                content=f"工具调用失败：参数必须是 JSON 对象，收到 {type(args).__name__}。",
            )

        errors = validate_arguments(tool.parameters, args)
        if errors:
            schema_hint = tool.example or "请按工具定义中的参数名和类型传参"
            return ToolResult(
                ok=False,
                error_type="bad_arguments",
                content="工具调用失败：参数不合法：" + "；".join(errors) + f"。正确示例：{schema_hint}",
            )

        try:
            result = tool.func(**args)
            if not isinstance(result, ToolResult):
                raise TypeError(f"工具 {name} 没有返回 ToolResult")
        except ToolError as exc:
            result = ToolResult(ok=False, error_type="tool_error", content=f"工具调用失败：{exc}")
        except Exception as exc:  # 兜底：工具 bug 不能打断整条循环
            result = ToolResult(
                ok=False,
                error_type="exec_error",
                content=f"工具调用失败：工具执行异常（{type(exc).__name__}: {exc}）。这是工具自身的问题，"
                        "不是用户输入的问题；可以换一种方式回答，或如实说明工具不可用。",
            )

        # 返回内容会被原样拼进上下文。超长内容既浪费 token，也会淹没模型注意力。
        if len(result.content) > self.max_content_chars:
            omitted = len(result.content) - self.max_content_chars
            result.content = (
                result.content[: self.max_content_chars]
                + f"\n……（内容过长，已截断 {omitted} 字符；如需更多请缩小查询范围）"
            )

        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result
