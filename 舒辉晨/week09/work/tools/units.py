"""
单位换算工具：长度 / 质量 / 数据量 / 时间 / 速度 / 面积 / 温度。

为什么单独做一个工具，而不是让模型自己算：
  「5 公里等于多少英里」模型大概能算对，但「120 华氏度是多少摄氏度」
  它给的公式经常少一个括号。而且换算系数（1 英里 = 1609.344 米）
  它记的是四舍五入值，算出来和标准值差一截。
  这类「有确定答案、但容易算错」的事，最适合交给工具。

设计取舍：
  1. 同一物理量的换算系数只写一遍，指向基准单位，避免两两写；
  2. 温度是仿射变换（有零点偏移），单独处理，不混进乘法表；
  3. 单位别名（米/公尺/m）统一归一，模型传中文也能用。
"""

import time

from . import envelope

TAG = "单位换算"

# 每个量纲选一个基准单位，系数表示「1 个该单位 = 多少个基准单位」
_FACTORS = {
    "length": {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "mi": 1609.344,
               "ft": 0.3048, "in": 0.0254, "yd": 0.9144, "nmi": 1852.0},
    "mass": {"kg": 1.0, "g": 0.001, "mg": 1e-6, "t": 1000.0,
             "lb": 0.45359237, "oz": 0.028349523125},
    "data": {"B": 1.0, "KB": 1024.0, "MB": 1024.0 ** 2, "GB": 1024.0 ** 3, "TB": 1024.0 ** 4},
    "time": {"s": 1.0, "ms": 0.001, "min": 60.0, "h": 3600.0, "day": 86400.0},
    "speed": {"m/s": 1.0, "km/h": 1 / 3.6, "mph": 0.44704, "kn": 0.514444},
    "area": {"m2": 1.0, "km2": 1e6, "ha": 10000.0, "acre": 4046.8564224, "ft2": 0.09290304},
    "temp": {"C": 1.0, "F": 1.0, "K": 1.0},
}

_CATEGORY_NAME = {
    "length": "长度", "mass": "质量", "data": "数据量",
    "time": "时间", "speed": "速度", "area": "面积", "temp": "温度",
}

_ALIASES = {
    # 长度
    "米": "m", "公尺": "m", "千米": "km", "公里": "km", "厘米": "cm", "公分": "cm",
    "毫米": "mm", "英里": "mi", "英尺": "ft", "英寸": "in", "码": "yd", "海里": "nmi",
    # 质量
    "千克": "kg", "公斤": "kg", "克": "g", "毫克": "mg", "吨": "t", "磅": "lb", "盎司": "oz",
    # 数据量
    "字节": "B", "千字节": "KB", "兆": "MB", "兆字节": "MB", "吉": "GB", "吉字节": "GB",
    "太": "TB", "太字节": "TB",
    # 时间
    "秒": "s", "毫秒": "ms", "分钟": "min", "小时": "h", "天": "day",
    # 速度
    "米每秒": "m/s", "公里每小时": "km/h", "千米每小时": "km/h", "英里每小时": "mph", "节": "kn",
    # 面积
    "平方米": "m2", "平米": "m2", "平方公里": "km2", "公顷": "ha", "英亩": "acre",
    "平方英尺": "ft2",
    # 温度
    "摄氏度": "C", "℃": "C", "°c": "C", "度": "C", "华氏度": "F", "℉": "F", "°f": "F",
    "开尔文": "K", "开": "K",
}


def _normalize(unit: str) -> str:
    raw = (unit or "").strip()
    if not raw:
        return ""
    key = raw.replace(" ", "")
    low = key.lower()

    for table in _FACTORS.values():
        for canonical in table:
            if canonical.lower() == low:
                return canonical

    if key in _ALIASES:
        return _ALIASES[key]
    if low in _ALIASES:
        return _ALIASES[low]
    return ""


def _category_of(unit: str) -> str:
    for category, table in _FACTORS.items():
        if unit in table:
            return category
    return ""


def _to_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return value * 9.0 / 5.0 + 32.0
    return value + 273.15


def _available(category: str) -> str:
    return "、".join(_FACTORS[category].keys())


def convert_unit(value, from_unit: str, to_unit: str) -> dict:
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    try:
        amount = float(value)
    except (TypeError, ValueError):
        return envelope.param(
            "convert_unit", "value", "数字", value,
            '{"value": 5, "from_unit": "km", "to_unit": "mi"}', elapsed(),
        )

    src = _normalize(from_unit)
    dst = _normalize(to_unit)

    if not src:
        return envelope.param(
            "convert_unit", "from_unit",
            "已知单位名或符号（可用中文，如 米、公里、磅、摄氏度）", from_unit,
            f'{{"value": 5, "from_unit": "km", "to_unit": "mi"}}。'
            f"支持的量纲：{'、'.join(_CATEGORY_NAME.values())}",
            elapsed(),
        )
    if not dst:
        return envelope.param(
            "convert_unit", "to_unit",
            "已知单位名或符号（可用中文）", to_unit,
            f'{{"value": 5, "from_unit": "km", "to_unit": "mi"}}',
            elapsed(),
        )

    c1 = _category_of(src)
    c2 = _category_of(dst)

    if c1 != c2:
        return envelope.param(
            "convert_unit", "to_unit",
            f"与 from_unit 同属一个量纲（{_CATEGORY_NAME[c1]}）", f"{dst}（{_CATEGORY_NAME[c2]}）",
            f"{_CATEGORY_NAME[c1]}可选：{_available(c1)}。不同量纲之间不能换算。",
            elapsed(),
        )

    if c1 == "temp":
        result = _from_celsius(_to_celsius(amount, src), dst)
    else:
        result = amount * _FACTORS[c1][src] / _FACTORS[c1][dst]

    result_text = f"{result:.6g}" if abs(result) < 1e12 else f"{result:.6e}"
    amount_text = f"{amount:g}"

    note = None
    if c1 == "data":
        note = "说明：按 1024 进位（1 KB = 1024 B）计算；厂商标称容量常用 1000 进位。"
    elif c1 == "temp":
        note = "说明：温度是仿射换算（有零点偏移），不是乘系数。"

    return envelope.ok(
        TAG,
        f"{amount_text} {src} = {result_text} {dst}",
        items=[f"结果：{result_text} {dst}", f"量纲：{_CATEGORY_NAME[c1]}"],
        source="本地换算表",
        note=note,
        data={
            "value": amount,
            "from": src,
            "to": dst,
            "category": c1,
            "result": result,
            "text": result_text,
        },
        latency_ms=elapsed(),
    )
