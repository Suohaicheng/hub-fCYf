# -*- coding: utf-8 -*-
"""安全计算器：用 AST 白名单求值，不执行任意 Python 代码。"""
from __future__ import annotations

import ast
import math
import re
from typing import Any

from .base import Tool, ToolResult, ToolSpec


class CalculatorTool(Tool):
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="calculator",
            description=(
                "精确计算数学表达式。支持 + - * / // % **、括号，以及 "
                "avg/sum/max/min/std/stdev/median/var/pct/sqrt/round 函数。"
                "涉及数字的请求应优先使用它，不要依赖语言模型心算。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "例如 avg(23, 45, 67, 89, 12) 或 (12+35)/2",
                    },
                    "extra_expressions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选，同一问题里的额外算式，例如同时求标准差",
                    },
                },
                "required": ["expression"],
            },
            returns="精确数值、格式化结果与表达式",
        )

    def _run(self, expression: str, extra_expressions=None) -> ToolResult:
        expressions = [str(expression)]
        if isinstance(extra_expressions, str):
            expressions.append(extra_expressions)
        elif isinstance(extra_expressions, (list, tuple)):
            expressions.extend(str(item) for item in extra_expressions)
        expressions = [item for item in expressions if item.strip()][:5]
        if not expressions:
            return ToolResult(ok=False, content="", error="表达式为空")

        items = []
        for raw in expressions:
            expr = _normalize(raw)
            if not expr:
                continue
            if len(expr) > 500:
                return ToolResult(ok=False, content="", error="表达式过长（上限 500 字符）")
            try:
                value = _eval(expr)
            except ZeroDivisionError:
                return ToolResult(ok=False, content="", error="除数不能为 0")
            except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
                return ToolResult(ok=False, content="", error=f"无法计算：{exc}")
            if isinstance(value, complex) or not math.isfinite(float(value)):
                return ToolResult(ok=False, content="", error="结果不是有限实数")
            if abs(float(value)) > 1e15:
                return ToolResult(ok=False, content="", error="结果超出安全范围（|x| ≤ 1e15）")
            items.append({
                "expression": expr,
                "value": value,
                "formatted": _fmt(value),
                "exact": isinstance(value, int),
            })

        if not items:
            return ToolResult(ok=False, content="", error="表达式为空")
        primary = items[0]
        content = "\n".join(
            f"计算表达式 `{item['expression']}` = **{item['formatted']}**"
            for item in items
        )
        return ToolResult(
            ok=True,
            content=content,
            data={
                "expression": primary["expression"],
                "value": primary["value"],
                "formatted": primary["formatted"],
                "exact": primary["exact"],
                "items": items,
            },
        )


# --------------------------- 安全求值 ---------------------------

_ALLOWED_CALLS = {
    "avg": lambda *xs: sum(xs) / len(xs),
    "mean": lambda *xs: sum(xs) / len(xs),
    "sum": lambda *xs: sum(xs),
    "max": lambda *xs: max(xs),
    "min": lambda *xs: min(xs),
    "std": lambda *xs: _std(xs, sample=False),
    "stdev": lambda *xs: _std(xs, sample=True),
    "var": lambda *xs: _variance(xs, sample=False),
    "median": lambda *xs: _median(*xs),
    "pct": lambda x, p: x * p / 100.0,
    "sqrt": math.sqrt,
    "round": round,
    "abs": abs,
}


def _std(values, sample: bool = False) -> float:
    return math.sqrt(_variance(values, sample))


def _variance(values, sample: bool = False) -> float:
    if len(values) < 2:
        raise ValueError("方差/标准差至少需要 2 个数")
    mean = sum(values) / len(values)
    denominator = len(values) - 1 if sample else len(values)
    return sum((x - mean) ** 2 for x in values) / denominator


def _median(*values) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("median 至少需要 1 个数")
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _normalize(expr: str) -> str:
    table = {
        "×": "*", "÷": "/", "（": "(", "）": ")", "，": ",",
        "－": "-", "＋": "+", "％": "%", "．": ".", "　": " ",
    }
    for src, dst in table.items():
        expr = expr.replace(src, dst)
    expr = expr.replace("^", "**")
    expr = expr.replace("−", "-")
    return expr.strip().strip("。；;")


def _eval(expr: str) -> Any:
    tree = ast.parse(expr, mode="eval")
    return _eval_node(tree.body)


def _eval_node(node) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("只允许数字常量")
        return node.value

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value

    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    ):
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if abs(right) > 12:
            raise ValueError("指数绝对值不能超过 12")
        return left ** right

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(item) for item in node.elts]

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in _ALLOWED_CALLS:
            raise ValueError(f"不支持的函数：{name}")
        if node.keywords:
            raise ValueError("函数不支持关键字参数")
        args = []
        for arg in node.args:
            value = _eval_node(arg)
            if isinstance(value, list):
                args.extend(value)
            else:
                args.append(value)
        return _ALLOWED_CALLS[name](*args)

    raise ValueError(f"不支持的语法：{type(node).__name__}")


def _fmt(value: Any) -> str:
    number = float(value)
    if number.is_integer():
        return f"{int(number):,}"
    text = f"{number:,.4f}".rstrip("0").rstrip(".")
    return text


# --------------------------- 自然语言 → 表达式 ---------------------------

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_EXPR_RE = re.compile(r"[0-9().+\-*/×÷%]+(?:\s*[0-9().+\-*/×÷%]+)*")


def extract_expression(query: str) -> str | None:
    """返回第一个可计算表达式；识别不了则返回 None。"""
    expressions = extract_expressions(query)
    return expressions[0] if expressions else None


def extract_expressions(query: str) -> list[str]:
    """把常见中文算术题转成表达式列表，支持“平均数 + 标准差”这类多问。

    这里只做“出题人意图”的轻量抽取，真正的计算与安全检查交给 CalculatorTool。
    """
    text = query.strip()
    numbers = [float(n) for n in _NUMBER_RE.findall(text)]

    has_math_word = any(
        word in text for word in (
            "计算", "算一算", "算出", "求平均", "平均数", "平均值", "均值",
            "标准差", "方差", "总和", "总计", "一共", "合计", "最大", "最小",
            "较大", "较小", "哪个大", "哪个小", "百分比", "百分之", "打",
            "折", "除以", "乘以", "加上", "减去",
        )
    )
    operator_between_numbers = bool(
        re.search(r"\d\s*[+\-*/×÷^]\s*\d", text)
    )
    has_percent = "%" in text or "％" in text
    if not (has_math_word or operator_between_numbers or has_percent) or not numbers:
        return []

    # 1) 明确的算式：优先保留括号与运算符
    compact = text.replace(" ", "")
    candidates = _EXPR_RE.findall(compact)
    for candidate in sorted(candidates, key=len, reverse=True):
        if len(candidate) >= 3 and re.search(r"[+\-*/×÷^%]", candidate) and \
                re.search(r"\d", candidate):
            # 纯日期（2021-08-08）会被误判；至少要求存在两个数字片段
            if len(_NUMBER_RE.findall(candidate)) >= 2:
                return [candidate]

    # 2) 折扣：原价 200 打 8 折
    if "折" in text:
        discount = re.search(r"(\d+(?:\.\d+)?)\s*折", text)
        if discount and numbers:
            price = next((n for n in numbers if n != float(discount.group(1))), numbers[0])
            rate = float(discount.group(1)) / 10
            return [f"{_plain_num(price)} * {_plain_num(rate)}"]

    # 3) 百分比：200 的 15%
    percent = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if percent and numbers:
        base = next((n for n in numbers if n != float(percent.group(1))), numbers[0])
        return [f"pct({_plain_num(base)}, {percent.group(1)})"]

    # 4) 统计类关键词：允许多个统计量同时出现
    expressions: list[str] = []
    if any(k in text for k in ("平均", "均值")):
        expressions.append(f"avg({_join(numbers)})")
    if "标准差" in text:
        expressions.append(f"std({_join(numbers)})")
    if "方差" in text:
        expressions.append(f"var({_join(numbers)})")
    if any(k in text for k in ("最大", "较大", "哪个大")):
        expressions.append(f"max({_join(numbers)})")
    if any(k in text for k in ("最小", "较小", "哪个小")):
        expressions.append(f"min({_join(numbers)})")
    if any(k in text for k in ("总和", "总计", "一共", "合计")):
        expressions.append(f"sum({_join(numbers)})")
    if expressions:
        return expressions

    # 5) “A 和 B 相差多少 / 多多少”之类的二元运算
    if len(numbers) == 2:
        if "相差" in text or "多多少" in text or "少多少" in text:
            return [f"abs({numbers[0]} - {numbers[1]})"]
        if "乘积" in text or "相乘" in text:
            return [f"{numbers[0]} * {numbers[1]}"]
        if "商" in text or "除以" in text:
            return [f"{numbers[0]} / {numbers[1]}"]
    return []


def _plain_num(number: float) -> str:
    return str(int(number)) if float(number).is_integer() else str(number)


def _join(numbers: list[float]) -> str:
    return ", ".join(_plain_num(n) for n in numbers)
