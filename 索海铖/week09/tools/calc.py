"""
计算器工具：用 Python eval 算四则表达式，但 eval 前先做白名单限制。

为什么不能裸 eval：expression 来自模型输出，直接执行等于把「任意代码执行」
入口交给模型（`__import__('os').system(...)`）。这里两道闸：
空 __builtins__ + 字符白名单（只放行数字和算术符号）。
这与 CLI 模式「子命令白名单」是同一个教学点：工具的输入永远不可信。
"""

import time
from . import messages

# 只放行数字、运算符、括号、小数点与空白；连字母都不允许（防 __import__、nan、inf 等名字）
_ALLOWED_CHARS = set("01234567890.+-*/%() \t")
_MAX_LEN = 200


def calculate(expression: str) -> dict:
    
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    started = time.perf_counter()


    def _fail(msg: str) -> dict:
        result["error_type"] = "exec_error"
        result["content"] = msg
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    expr = (expression or "").strip()

    if not expr or len(expr) > _MAX_LEN:
        return _fail(messages.param_block(
            "calculate", "expression",
            f"非空且不超过 {_MAX_LEN} 字符的算术表达式",
            expression, example="(1478.93 - 1469.00) / 1469.00 * 100"
        ))

    bad = sorted(set(expr) - _ALLOWED_CHARS)
    if bad:
        return _fail(messages.param_block(
            "calculate", "expression",
            "只含数字与 + - * / // % ** ( ) . 及空格",
            expression, example="(1478.93 - 1469.00) / 1469.00 * 100"
        ))

    try:
        value = eval(expr, {"__builtins__": {}}, {})
    except ZeroDivisionError:
        return _fail(messages.fail_block(
            "计算", f"表达式 {expr} 出现除以 0",
            ["检查除数是否应为非零值"]
        ))
    except (SyntaxError, TypeError, OverflowError, ValueError) as e:
        return _fail(messages.fail_block(
            "计算", f"表达式 {expr} 无法计算: {type(e).__name__}",
            ["检查括号、运算符是否成对完整", "确认表达式只含数字与算术符号"]
        ))

    shown = str(value) if isinstance(value, int) else f"{float(value):.10g}"

    return {
            "ok": True,
            "content": messages.ok_block(
                "计算", f"{expr} = {shown}",
                source="Paython eval", as_of=messages.now_str(),
                note="这是精确计算值；百分比等口径请在答案里说明。"
            ),
            "error_type": None,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "data": {"expression": expr, "result": value}
    }

