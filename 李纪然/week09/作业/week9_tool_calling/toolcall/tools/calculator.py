"""calculator：安全地计算数学表达式。

为什么不用 ``eval``
------------------
``eval("__import__('os').system('rm -rf /')")`` 也能“算”出结果。
模型生成的表达式必须当成**不可信输入**：这里用 ``ast`` 白名单，
只允许数字、四则运算、乘方、括号、少量数学函数和常量。
另外限制表达式长度、指数大小和中间结果大小，防止 ``9**9**9`` 这类
把进程算死的输入（模型真的会写出来）。
"""

from __future__ import annotations

import ast
import math
import re
import warnings

from ..types import ToolResult
from .registry import Tool, ToolError

MAX_EXPRESSION_CHARS = 200
MAX_NODES = 120
MAX_EXPONENT = 500
MAX_INT_BITS = 12000
MAX_ABS_CONSTANT = 1e15

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARY = (ast.UAdd, ast.USub)
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_TRANSLATION = str.maketrans({
    "×": "*", "÷": "/", "＋": "+", "－": "-", "−": "-",
    "（": "(", "）": ")", "，": ",", "。": "",
    "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
    "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
})


def _normalize(raw: str) -> str:
    """把中文/全角写法归一成 Python 表达式，方便模型和用户少踩格式坑。"""
    expr = str(raw or "").strip().translate(_TRANSLATION)

    # 中文口述：2的10次方、144的平方、根号144
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*的\s*(\d+)\s*次方", r"(\1**\2)", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*的\s*平方", r"(\1**2)", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*的\s*立方", r"(\1**3)", expr)
    expr = re.sub(r"根号\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", expr)

    # 口述运算符
    for word, op in (("乘以", "*"), ("除以", "/"), ("加上", "+"), ("减去", "-"),
                     ("乘", "*"), ("加", "+"), ("减", "-")):
        expr = expr.replace(word, op)

    # 千分位：1,234,567 -> 1234567（只删数字之间的逗号）
    expr = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expr)
    expr = expr.replace("^", "**")
    expr = re.sub(r"\s+", "", expr)
    return expr


def normalize_expression(raw: str) -> str:
    """公开的口述表达式归一化，离线规划器也复用它。"""
    return _normalize(raw)


def _check(node: ast.AST) -> None:
    """AST 白名单校验；遇到任何不认识的节点直接拒绝。"""
    if isinstance(node, ast.Expression):
        _check(node.body)
    elif isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError(f"只支持数字常量，不支持 {type(value).__name__}。")
        if isinstance(value, float) and not math.isfinite(value):
            raise ToolError("数字必须是有限值，不支持 inf / nan。")
        if isinstance(value, int) and abs(value) > 10 ** 308:
            raise ToolError("数字常量过大，请拆分计算。")
        if isinstance(value, float) and abs(value) > MAX_ABS_CONSTANT:
            raise ToolError(f"数字常量请不要超过 {MAX_ABS_CONSTANT:g}。")
    elif isinstance(node, ast.Name):
        if node.id not in _CONSTANTS:
            raise ToolError(
                f"不认识的名称 `{node.id}`；可用常量只有 pi、e、tau。"
                "如果需要变量，请把具体数字直接写进表达式。"
            )
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ToolError(f"不支持运算符 {type(node.op).__name__}；可用 + - * / // % **。")
        if isinstance(node.op, ast.Pow):
            exponent = _literal_int(node.right)
            if exponent is None:
                raise ToolError("乘方的指数必须写成整数常量，例如 2**10，不支持 9**9**9。")
            if abs(exponent) > MAX_EXPONENT:
                raise ToolError(f"指数绝对值不能超过 {MAX_EXPONENT}。")
        _check(node.left)
        _check(node.right)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARY):
            raise ToolError("只支持正负号 + / -。")
        _check(node.operand)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise ToolError(
                "只支持这些函数：sqrt、abs、round、min、max、log、log10、exp、floor、ceil。"
            )
        if node.keywords:
            raise ToolError("函数不支持关键字参数，请按位置传参，例如 round(3.14159, 2)。")
        for arg in node.args:
            _check(arg)
    else:
        raise ToolError(f"表达式里不允许出现 {type(node).__name__} 结构。")


def _literal_int(node: ast.AST) -> int | None:
    """把 ``10`` / ``-3`` 这类字面量取出来；其他形式一律拒绝。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _literal_int(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _guard(value: float | int) -> float | int:
    """挡住计算结果爆炸，保证工具是 O(毫秒) 返回而不是把内存吃光。"""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ToolError("计算结果超出浮点数范围（溢出）。")
    elif isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise ToolError("计算结果过大，请缩小数字或指数。")
    return value


def _eval(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval(node.left)
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(left) > 1e6:
                raise ToolError("乘方的底数绝对值请不要超过 1e6。")
        try:
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.FloorDiv):
                value = left // right
            elif isinstance(node.op, ast.Mod):
                value = left % right
            else:
                value = left ** right
        except ZeroDivisionError:
            raise ToolError("除数不能为 0。") from None
        except OverflowError:
            raise ToolError("计算结果溢出。") from None
        return _guard(value)
    if isinstance(node, ast.Call):
        func = _FUNCTIONS[node.func.id]
        args = [_eval(arg) for arg in node.args]
        try:
            return _guard(func(*args))
        except ZeroDivisionError:
            raise ToolError("除数不能为 0。") from None
        except ValueError as exc:
            raise ToolError(f"函数 {node.func.id} 的参数超出定义域：{exc}") from None
        except TypeError as exc:
            raise ToolError(f"函数 {node.func.id} 的参数个数或类型不对：{exc}") from None
        except OverflowError:
            raise ToolError("函数计算结果溢出。") from None
    raise ToolError("表达式包含不允许的结构。")


def format_number(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    if value == 0 or abs(value) < 1e-15:
        return "0"
    if abs(value) >= 1e16 or abs(value) < 1e-6:
        return f"{value:.10e}".replace("e+", "e")
    return f"{value:.12g}"


def calculate(expression: str) -> ToolResult:
    """工具入口：成功返回 ToolResult；业务失败抛 ToolError，由 registry 统一转成
    ToolResult，保证任何情况下模型都能收到一条可读的错误消息。"""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("expression 不能为空，请传入一个数学表达式，例如 (12.5+3)*4。")

    expr = _normalize(expression)
    if len(expr) > MAX_EXPRESSION_CHARS:
        raise ToolError(f"表达式太长（{len(expr)} 字符），请控制在 {MAX_EXPRESSION_CHARS} 字符以内。")
    if not expr:
        raise ToolError("归一化后表达式为空，请检查输入。")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ToolError(
            f"表达式语法错误：`{expr}`。"
            "请只使用数字、+ - * / // % **、括号，例如 (12.5+3)*4。"
            "乘方用 **（也接受 ^），不要写 =、x 或中文。"
        ) from None

    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ToolError(f"表达式过于复杂（节点数超过 {MAX_NODES}），请拆成几步计算。")

    _check(tree)
    value = _eval(tree)
    formatted = format_number(value)

    note = ""
    if isinstance(value, float) and not value.is_integer():
        note = "（浮点计算，保留 12 位有效数字）"

    return ToolResult(
        ok=True,
        content=f"计算结果：{expr} = {formatted}{note}",
        data={"expression": expr, "result": formatted, "raw_result": value},
    )


TOOL = Tool(
    name="calculator",
    description=(
        "计算数学表达式。凡是涉及算术（加减乘除、乘方、开方、百分比、取整）都必须调用本工具，"
        "不要心算，也不要把中间结果手算后再传。"
        "expression 使用 Python 语法：+ - * / // % **、括号；支持 sqrt、abs、round、min、max、"
        "log、log10、exp、floor、ceil 以及常量 pi、e。"
        "注意 % 是取模运算符；百分比请写成 100*20/100，不要写 20%。"
        "示例：(12.5+3)*4、2**10、sqrt(144)+abs(-3)、round(100/7, 2)、30*0.8。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的表达式，如 (12.5+3)*4。乘方用 ** 或 ^，开方用 sqrt(144)。",
            }
        },
        "required": ["expression"],
    },
    func=calculate,
    example='{"expression": "(12.5+3)*4"}',
)


if __name__ == "__main__":  # 方便单独调试：python -m toolcall.tools.calculator
    for demo in ["(12.5+3)*4", "2的10次方", "sqrt(144)+abs(-3)", "1/0", "__import__('os')"]:
        result = TOOL.func(expression=demo)
        print(demo, "->", result.ok, result.content, result.error_type)
