"""
安全计算器工具 —— 作为 Harness 可调用的外部工具示例

使用 Python ast 模块做表达式安全校验，避免直接 eval 带来的注入风险。
只允许数字、小数点、括号、加减乘除运算符。
"""
import ast
import operator

from harness.tool import Tool


# 允许的二元运算符
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

# 允许的一元运算符
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    """递归计算 ast 节点的值，只允许安全节点"""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    if isinstance(node, ast.Constant):
        # 只允许数字
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")

    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_func = _BIN_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"不支持的二元运算符: {type(node.op).__name__}")
        return op_func(left, right)

    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_func = _UNARY_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op_func(operand)

    raise ValueError(f"不支持的语法节点: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """
    安全计算数学表达式。

    Args:
        expression: 形如 "2 + 3 * 4" 或 "(15 - 7) / 4" 的字符串

    Returns:
        计算结果（float）

    Raises:
        ValueError: 表达式包含不支持的内容或语法错误
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"表达式语法错误: {e.msg}") from e

    result = _safe_eval(tree)
    return float(result)


class CalculatorTool(Tool):
    """Harness 可注册的计算器工具"""

    name = "calculator"
    description = "当需要计算数学表达式时使用此工具。支持 + - * / 和括号，例如用户问'23*47等于多少'、'(15+27)*3-42'。"
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式字符串",
            }
        },
        "required": ["expression"],
    }

    def run(self, expression: str) -> str:
        """执行计算，返回结果字符串"""
        result = safe_calculate(expression)
        # 如果是整数就去掉多余的小数点，否则保留
        if result == int(result):
            return str(int(result))
        return str(result)
