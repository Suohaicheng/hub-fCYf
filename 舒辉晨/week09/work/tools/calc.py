"""
计算器工具：安全地求值数学表达式。

为什么不用 eval()：
  表达式是模型生成的，而模型会被用户的话带偏。eval("__import__('os')...")
  就是一次任意代码执行。这里用 ast 走白名单：只允许数字、四则运算、
  乘方、取模、整除、几个纯数学函数和常量，其余语法一律拒绝。

为什么不用别的库：
  白名单解析四十行就够，装一个 sympy 反而是给演示加依赖。
"""

import ast
import math
import operator
import time

from . import envelope

TAG = "计算"
MAX_LEN = 200
MAX_ABS = 1e15
MAX_EXPONENT = 100

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

_CONSTS = {"pi": math.pi, "e": math.e}


class _BadExpression(ValueError):
    pass


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _BadExpression("只支持数字，不支持字符串或其他类型")
        return node.value

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise _BadExpression(f"不支持的运算符 {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise _BadExpression(f"指数过大（上限 {MAX_EXPONENT}），请拆成多步估算")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise _BadExpression("不支持的一元运算符")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _BadExpression("只支持直接写函数名，如 sqrt(9)")
        fn = _FUNCS.get(node.func.id)
        if fn is None:
            allowed = "、".join(sorted(_FUNCS))
            raise _BadExpression(f"不支持的函数 {node.func.id}；可用：{allowed}")
        if node.keywords:
            raise _BadExpression("不支持关键字参数")
        return fn(*[_eval_node(arg) for arg in node.args])

    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise _BadExpression(f"不认识的变量 {node.id}；常量只有 pi 和 e")

    raise _BadExpression(f"表达式里不允许出现 {type(node).__name__}")


def _fmt(value) -> str:
    """整数就按整数写，小数保留 10 位有效数字再去掉尾零。"""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    text = f"{float(value):.10g}"
    return text


def calculate(expression: str) -> dict:
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    raw = (expression or "").strip()
    if not raw:
        return envelope.param(
            "calculate", "expression", "非空的数学表达式", expression,
            '{"expression": "(128*3-24)/4"}', elapsed(),
        )
    if len(raw) > MAX_LEN:
        return envelope.param(
            "calculate", "expression", f"长度不超过 {MAX_LEN} 个字符", len(raw),
            '{"expression": "sqrt(2)*100"}', elapsed(),
        )

    # 模型常见的手滑：把 ×、÷、^ 当乘除乘方用
    normalized = (
        raw.replace("×", "*").replace("÷", "/").replace("^", "**")
        .replace("，", ",").replace("（", "(").replace("）", ")")
    )

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return envelope.param(
            "calculate", "expression", "合法的数学表达式（不要写等号或中文）", expression,
            '{"expression": "2*(3+4)"}', elapsed(),
        )

    try:
        value = _eval_node(tree)
    except _BadExpression as e:
        return envelope.param(
            "calculate", "expression", "只含数字、+ - * / // % **、括号、常用数学函数", expression,
            f'{{"expression": "sqrt(16)+2**3"}}。原因：{e}', elapsed(),
        )
    except ZeroDivisionError:
        return envelope.fail(
            TAG, "除数为 0，无法计算。",
            next_steps=["检查表达式里是否有 /0", "如果是求极限或比例，改写公式后再算"],
            latency_ms=elapsed(),
        )
    except (OverflowError, ValueError) as e:
        return envelope.fail(
            TAG, f"计算结果溢出或超出定义域（{type(e).__name__}）。",
            next_steps=["缩小数值范围", "分步计算并保留中间结果"],
            latency_ms=elapsed(),
        )

    if isinstance(value, complex) or not math.isfinite(float(value)):
        return envelope.fail(
            TAG, "结果不是有限实数。",
            next_steps=["检查是否对负数开方或除以 0", "换一种写法重算"],
            latency_ms=elapsed(),
        )
    if abs(value) > MAX_ABS:
        return envelope.fail(
            TAG, f"结果超过 {MAX_ABS:.0e}，超出本工具的可信范围。",
            next_steps=["换用科学计数法分步计算", "确认数量级是否写错"],
            latency_ms=elapsed(),
        )

    text = _fmt(value)
    return envelope.ok(
        TAG,
        f"{normalized} = {text}",
        items=[f"结果：{text}"],
        source="本地计算（Python 浮点）",
        note="说明：浮点计算可能存在末位误差，金额类结果请按需要的精度四舍五入。",
        data={"expression": normalized, "result": float(value), "text": text},
        latency_ms=elapsed(),
    )
