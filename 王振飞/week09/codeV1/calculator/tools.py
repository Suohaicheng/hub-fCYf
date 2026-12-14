"""统一运算工具层：纯运算函数 + 工具描述 + 参数校验与白名单分派。

三种调用方式最终都执行本文件中的函数，保证相同参数有一致的数学行为。
模型文本始终作为数据处理，不使用 eval，也不执行模型生成的 Python 代码。
"""
import inspect
import math
import time


def add(a, b):
    """加法，返回 a + b。"""
    return a + b


def subtract(a, b):
    """减法，保留参数顺序，返回 a - b。"""
    return a - b


def multiply(a, b):
    """乘法，返回 a × b。"""
    return a * b


def divide(a, b):
    """除法，b 为除数；除零是明确错误，不返回无穷大。"""
    if b == 0:
        raise ValueError("除数不能为 0")
    return a / b


def square(x):
    """平方，返回 x²。"""
    return x * x


def square_root(x):
    """实数平方根；本计算器不处理复数，因此拒绝负数。"""
    if x < 0:
        raise ValueError("实数范围内负数不能开平方根")
    return math.sqrt(x)


def power(a, b):
    """返回 a 的 b 次方；math.pow 对实数域之外的情况抛出异常。"""
    if a == 0 and b < 0:
        raise ValueError("0 不能取负指数")
    return math.pow(a, b)


def percentage(x):
    """把百分数转换成比例，如 15 → 0.15；取余运算由 modulo 单独实现。"""
    return x / 100


def reciprocal(x):
    """倒数，复用除法函数的除零检查。"""
    return divide(1, x)


def negate(x):
    """变号，返回 -x。"""
    return -x


def modulo(a, b):
    """取余，使用 Python 的余数规则；余数符号遵循除数 b 的符号。"""
    if b == 0:
        raise ValueError("取余的除数不能为 0")
    return a % b


def factorial(x):
    """非负整数阶乘；上限 170 使结果可保持在有限双精度数值范围内。"""
    if x != int(x) or not 0 <= x <= 170:
        raise ValueError("阶乘只支持 0 到 170 的整数")
    return math.factorial(int(x))


def logarithm(x, base):
    """返回以 base 为底的 x 的对数，并检查真数和底数的定义域。"""
    if x <= 0 or base <= 0 or base == 1:
        raise ValueError("对数要求 x > 0，底数 > 0 且不等于 1")
    return math.log(x, base)


def sine(x):
    """正弦；输入单位为弧度，角度输入需先由模型调用工具换算。"""
    return math.sin(x)


def cosine(x):
    """余弦；输入单位为弧度。"""
    return math.cos(x)


# 唯一工具目录：外部名称 → (实际函数, 给模型看的中文说明)。新增运算先在这里注册。
REGISTRY = {
    "add": (add, "加法：a + b"),
    "subtract": (subtract, "减法：a - b"),
    "multiply": (multiply, "乘法：a × b"),
    "divide": (divide, "除法：a ÷ b，b 不得为 0"),
    "square": (square, "平方：x²"),
    "square_root": (square_root, "平方根：√x，仅实数"),
    "power": (power, "幂：a 的 b 次方，仅实数"),
    "percentage": (percentage, "百分数转换：x% = x / 100；不是 a % b 的取余"),
    "reciprocal": (reciprocal, "倒数：1/x"),
    "negate": (negate, "变号：-x"),
    "modulo": (modulo, "取余：a % b，使用 Python 余数规则"),
    "factorial": (factorial, "阶乘：x!，只接受 0 到 170 的整数"),
    "logarithm": (logarithm, "以 base 为底的 x 的对数"),
    "sine": (sine, "正弦 sin(x)，x 的单位必须是弧度"),
    "cosine": (cosine, "余弦 cos(x)，x 的单位必须是弧度"),
}


def tool_specs():
    """由函数签名生成 JSON Schema；参数名、必填项与实际函数保持一致。

    additionalProperties=False 告诉模型不要添加额外字段；运行时仍会再次严格校验。
    """
    return [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {
            p: {"type": "number", "description": f"运算参数 {p}"}
            for p in inspect.signature(fn).parameters
        }, "required": list(inspect.signature(fn).parameters), "additionalProperties": False},
    }} for name, (fn, description) in REGISTRY.items()]


def dispatch(name, arguments):
    """校验并执行一次运算，统一返回 ok/value/error/latency_ms。

    数学错误也作为结果返回，不让异常打断整个对话；模型可以读到错误并解释。
    """
    started = time.perf_counter()
    try:
        if name not in REGISTRY:
            raise ValueError(f"未知工具：{name}")
        fn = REGISTRY[name][0]
        expected = set(inspect.signature(fn).parameters)
        if not isinstance(arguments, dict) or set(arguments) != expected:
            raise ValueError(f"参数必须且只能包含：{', '.join(sorted(expected))}")
        for value in arguments.values():
            # bool 在 Python 中属于 int 的子类，需要显式排除，避免 True 被当作数字 1。
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("运算参数必须是数字")
            if not math.isfinite(value) or abs(value) > 1e100:
                raise ValueError("输入必须是有限数字，且绝对值不超过 1e100")
        # 仅调用注册表内的函数；**arguments 按参数名传值，不依赖 JSON 字段顺序。
        value = fn(**arguments)
        if not math.isfinite(value):
            raise ValueError("结果超出有限数值范围")
        result = {"ok": True, "value": value, "error": None}
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        result = {"ok": False, "value": None, "error": str(exc)}
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result
