"""unit_convert：同一物理量类别内的单位换算。

刻意**不做货币换算**：汇率是实时数据，写死一张汇率表等于教模型说谎。
货币需要另接行情工具；这里的表全部是国际单位制定义或常用近似值，
返回值里写明类别和「1 源单位 = ? 目标单位」，让模型能复核。
"""

from __future__ import annotations

import math

from ..types import ToolResult
from .registry import Tool, ToolError

# 每个类别以「换算到基准单位」的系数表示（温度单独处理）
_UNITS: dict[str, dict[str, float]] = {
    "length": {
        "m": 1.0,
        "km": 1000.0,
        "cm": 0.01,
        "mm": 0.001,
        "um": 1e-6,
        "mi": 1609.344,
        "ft": 0.3048,
        "in": 0.0254,
        "yd": 0.9144,
        "nmi": 1852.0,
    },
    "mass": {
        "kg": 1.0,
        "g": 0.001,
        "mg": 1e-6,
        "t": 1000.0,
        "lb": 0.45359237,
        "oz": 0.028349523125,
    },
    "data": {
        "b": 1.0,
        "kb": 1024.0,
        "mb": 1024.0 ** 2,
        "gb": 1024.0 ** 3,
        "tb": 1024.0 ** 4,
    },
    "time": {
        "s": 1.0,
        "min": 60.0,
        "h": 3600.0,
        "day": 86400.0,
        "week": 604800.0,
    },
    "speed": {
        "mps": 1.0,
        "kmh": 1 / 3.6,
        "mph": 0.44704,
        "knot": 0.5144444444444445,
    },
    "temperature": {"c": 1.0, "f": 1.0, "k": 1.0},
}

_CATEGORY_NAMES = {
    "length": "长度",
    "mass": "质量",
    "data": "数据量",
    "time": "时间",
    "speed": "速度",
    "temperature": "温度",
}

# 显示名（工具内部一律用上面的基准单位符号）
_DISPLAY = {
    "m": "米", "km": "公里", "cm": "厘米", "mm": "毫米", "um": "微米",
    "mi": "英里", "ft": "英尺", "in": "英寸", "yd": "码", "nmi": "海里",
    "kg": "千克", "g": "克", "mg": "毫克", "t": "吨", "lb": "磅", "oz": "盎司",
    "b": "字节", "kb": "千字节", "mb": "兆字节", "gb": "吉字节", "tb": "太字节",
    "s": "秒", "min": "分钟", "h": "小时", "day": "天", "week": "周",
    "mps": "米/秒", "kmh": "公里/小时", "mph": "英里/小时", "knot": "节",
    "c": "摄氏度", "f": "华氏度", "k": "开尔文",
}

_ALIASES = {
    # 长度
    "m": "m", "米": "m", "公尺": "m", "meter": "m", "metre": "m", "meters": "m",
    "km": "km", "公里": "km", "千米": "km", "kilometer": "km", "kilometre": "km",
    "cm": "cm", "厘米": "cm", "公分": "cm",
    "mm": "mm", "毫米": "mm",
    "um": "um", "微米": "um",
    "mi": "mi", "英里": "mi", "mile": "mi", "miles": "mi",
    "ft": "ft", "英尺": "ft", "foot": "ft", "feet": "ft",
    "in": "in", "英寸": "in", "inch": "in", "inches": "in",
    "yd": "yd", "码": "yd", "yard": "yd", "yards": "yd",
    "nmi": "nmi", "海里": "nmi", "nauticalmile": "nmi",
    # 质量
    "kg": "kg", "千克": "kg", "公斤": "kg", "kilogram": "kg",
    "g": "g", "克": "g", "gram": "g",
    "mg": "mg", "毫克": "mg",
    "t": "t", "吨": "t", "ton": "t", "tonne": "t",
    "lb": "lb", "磅": "lb", "pound": "lb", "pounds": "lb",
    "oz": "oz", "盎司": "oz", "ounce": "oz",
    # 数据
    "b": "b", "字节": "b", "byte": "b", "bytes": "b",
    "kb": "kb", "千字节": "kb", "kib": "kb",
    "mb": "mb", "兆字节": "mb", "mib": "mb",
    "gb": "gb", "吉字节": "gb", "gib": "gb",
    "tb": "tb", "太字节": "tb", "tib": "tb",
    # 时间
    "s": "s", "秒": "s", "sec": "s", "second": "s", "seconds": "s",
    "min": "min", "分钟": "min", "minute": "min", "minutes": "min",
    "h": "h", "小时": "h", "hour": "h", "hours": "h",
    "day": "day", "天": "day", "days": "day",
    "week": "week", "周": "week", "星期": "week", "weeks": "week",
    # 速度
    "mps": "mps", "m/s": "mps", "米每秒": "mps", "米/秒": "mps",
    "kmh": "kmh", "km/h": "kmh", "公里每小时": "kmh", "公里/小时": "kmh", "kph": "kmh",
    "mph": "mph", "英里每小时": "mph", "英里/小时": "mph",
    "knot": "knot", "节": "knot", "knots": "knot",
    # 温度
    "c": "c", "°c": "c", "℃": "c", "摄氏度": "c", "摄氏": "c", "celsius": "c",
    "f": "f", "°f": "f", "℉": "f", "华氏度": "f", "华氏": "f", "fahrenheit": "f",
    "k": "k", "开尔文": "k", "开": "k", "kelvin": "k",
}


def supported_aliases() -> tuple[str, ...]:
    """按长度降序返回所有别名，供离线规划器拼正则（长的优先，避免 ``公里`` 被 ``里`` 抢走）。"""
    return tuple(sorted(_ALIASES, key=len, reverse=True))


def _parse_unit(raw: str) -> tuple[str, str]:
    """返回 (类别, 基准符号)。未知单位直接报错，并给出可用单位。"""
    key = str(raw or "").strip().lower().replace(" ", "")
    if "平方" in key or "立方" in key or "面积" in key or "体积" in key:
        raise ToolError(
            f"暂不支持面积/体积单位 `{raw}`。本工具只支持一维长度、质量、温度、数据量、时间和速度；"
            "例如把「平方米」拆成两步也无法得到正确结果，请改用长度工具或手工给出换算系数。"
        )
    if key in _ALIASES:
        symbol = _ALIASES[key]
        for category, units in _UNITS.items():
            if symbol in units:
                return category, symbol
    # 也接受 "华氏度(°F)" 这种带括号的写法
    for alias, symbol in _ALIASES.items():
        if len(alias) >= 2 and alias in key:
            for category, units in _UNITS.items():
                if symbol in units:
                    return category, symbol

    supported = "；".join(
        f"{_CATEGORY_NAMES[cat]}：{'、'.join(_DISPLAY[s] for s in units)}"
        for cat, units in _UNITS.items()
    )
    raise ToolError(
        f"不认识单位 `{raw}`。支持的单位如下——{supported}。"
        "请换成上表中的中文名或符号；货币不在本工具范围内（汇率是实时数据）。"
    )


def _to_celsius(value: float, symbol: str) -> float:
    if symbol == "c":
        return value
    if symbol == "f":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_celsius(celsius: float, symbol: str) -> float:
    if symbol == "c":
        return celsius
    if symbol == "f":
        return celsius * 9.0 / 5.0 + 32.0
    return celsius + 273.15


def _fmt(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1e12 or abs(value) < 1e-6:
        return f"{value:.8e}"
    return f"{value:.10g}"


def convert(value: float, from_unit: str, to_unit: str) -> ToolResult:
    from_category, from_symbol = _parse_unit(from_unit)
    to_category, to_symbol = _parse_unit(to_unit)

    if from_category != to_category:
        raise ToolError(
            f"单位不匹配：`{from_unit}` 是{_CATEGORY_NAMES[from_category]}单位，"
            f"`{to_unit}` 是{_CATEGORY_NAMES[to_category]}单位。"
            "同一次换算只能在同一个类别内进行；如果要做复合换算，请拆成两步。"
        )

    if from_category != "temperature" and value < 0:
        raise ToolError(f"{_CATEGORY_NAMES[from_category]}不能为负数，收到 {value}。")

    if from_category == "temperature":
        celsius = _to_celsius(float(value), from_symbol)
        if celsius < -273.15 - 1e-9:
            raise ToolError(
                f"{value}{_DISPLAY[from_symbol]}低于绝对零度（-273.15 摄氏度），不是有效的温度。"
            )
        result = _from_celsius(celsius, to_symbol)
        detail = "温度按 °F = °C × 9/5 + 32、K = °C + 273.15 换算"
    else:
        result = float(value) * _UNITS[from_category][from_symbol] / _UNITS[from_category][to_symbol]
        one_source = _UNITS[from_category][from_symbol] / _UNITS[from_category][to_symbol]
        detail = f"1 {_DISPLAY[from_symbol]} = {_fmt(one_source)} {_DISPLAY[to_symbol]}"

    if not math.isfinite(result):
        raise ToolError("换算结果超出浮点数范围，请把数值拆小后再算。")

    from_display = _DISPLAY[from_symbol]
    to_display = _DISPLAY[to_symbol]
    return ToolResult(
        ok=True,
        content=(
            f"换算结果：{_fmt(float(value))} {from_display} = {_fmt(result)} {to_display}"
            f"（{_CATEGORY_NAMES[from_category]}；{detail}）"
        ),
        data={
            "value": value,
            "from": from_symbol,
            "to": to_symbol,
            "category": from_category,
            "result": result,
        },
    )


TOOL = Tool(
    name="unit_convert",
    description=(
        "在同一物理量类别内换算单位。支持长度（米/公里/厘米/英里/英尺/英寸/码/海里）、"
        "质量（千克/克/吨/磅/盎司）、温度（摄氏度/华氏度/开尔文）、"
        "数据量（字节/KB/MB/GB/TB，按 1024 进制）、时间（秒/分钟/小时/天/周）、"
        "速度（米每秒/公里每小时/英里每小时/节）。"
        "不支持货币换算（汇率是实时数据，需要另接行情工具）。"
        "示例：5 公里转英里、30 摄氏度转华氏度。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "value": {"type": "number", "description": "要换算的数值，例如 5 或 30"},
            "from_unit": {"type": "string", "description": "源单位，中文或符号均可，如 公里 / km"},
            "to_unit": {"type": "string", "description": "目标单位，如 英里 / mi"},
        },
        "required": ["value", "from_unit", "to_unit"],
    },
    func=convert,
    example='{"value": 5, "from_unit": "公里", "to_unit": "英里"}',
)
