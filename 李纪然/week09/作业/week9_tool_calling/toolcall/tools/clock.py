"""get_current_time：带时区的当前时间。

模型的知识有截止日期，它不知道“今天”是几号。凡是相对时间问题
（现在几点、今天星期几、还有几天）都必须先问这个工具，不能让模型猜。

时区解析顺序：常见城市别名 → 固定偏移（UTC+8）→ IANA 名称（Asia/Shanghai）。
Windows 上没有 IANA 时区库时，可 ``pip install tzdata``。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone as dt_timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..types import ToolResult
from .registry import Tool, ToolError

_WEEKDAYS = "一二三四五六日"

_ALIASES = {
    "北京": "Asia/Shanghai", "上海": "Asia/Shanghai", "中国": "Asia/Shanghai",
    "北京时间": "Asia/Shanghai", "beijing": "Asia/Shanghai", "shanghai": "Asia/Shanghai",
    "香港": "Asia/Hong_Kong", "台北": "Asia/Taipei", "东京": "Asia/Tokyo",
    "日本": "Asia/Tokyo", "tokyo": "Asia/Tokyo", "首尔": "Asia/Seoul",
    "新加坡": "Asia/Singapore", "singapore": "Asia/Singapore",
    "纽约": "America/New_York", "newyork": "America/New_York", "new_york": "America/New_York",
    "洛杉矶": "America/Los_Angeles", "losangeles": "America/Los_Angeles",
    "旧金山": "America/Los_Angeles", "西雅图": "America/Los_Angeles",
    "芝加哥": "America/Chicago", "伦敦": "Europe/London", "london": "Europe/London",
    "巴黎": "Europe/Paris", "柏林": "Europe/Berlin", "莫斯科": "Europe/Moscow",
    "悉尼": "Australia/Sydney", "sydney": "Australia/Sydney",
    "迪拜": "Asia/Dubai", "孟买": "Asia/Kolkata", "印度": "Asia/Kolkata",
    "utc": "UTC", "gmt": "UTC", "utc+0": "UTC", "z": "UTC",
}

# 测试时替换这个函数，生产代码永远读系统时钟
_clock = datetime.now


def _resolve_timezone(raw: str) -> tuple[tzinfo, str]:
    key = str(raw or "").strip()
    lowered = key.lower().replace(" ", "")

    if lowered in {"local", "本地", "本地时间"}:
        local = _clock(None).astimezone()
        return local.tzinfo or dt_timezone.utc, "本地时区"

    if lowered in _ALIASES:
        name = _ALIASES[lowered]
    elif lowered in {"北京时间", "中国标准时间"}:
        name = "Asia/Shanghai"
    else:
        # 支持 UTC+8 / GMT-5 / +08:00 这类固定偏移
        fixed = _parse_fixed_offset(key)
        if fixed is not None:
            return fixed[0], fixed[1]
        name = key

    if name.upper() == "UTC":
        return dt_timezone.utc, "UTC"

    try:
        return ZoneInfo(name), name
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise ToolError(
            f"无法识别时区 `{raw}`。请使用 IANA 名称（如 Asia/Shanghai、America/New_York、"
            "Europe/London）或常见城市名（北京、纽约、东京、伦敦），"
            "也可以写固定偏移 UTC+8。"
        ) from None


def _parse_fixed_offset(raw: str) -> tuple[dt_timezone, str] | None:
    text = raw.strip().upper().replace(" ", "")
    if not text:
        return None
    if text.startswith("UTC"):
        text = text[3:]
    elif text.startswith("GMT"):
        text = text[3:]
    if not text or text[0] not in "+-":
        return None
    sign = 1 if text[0] == "+" else -1
    body = text[1:]
    if ":" in body:
        hours_text, minutes_text = body.split(":", 1)
    elif len(body) > 2:
        hours_text, minutes_text = body[:-2], body[-2:]
    else:
        hours_text, minutes_text = body, "0"
    try:
        hours = int(hours_text)
        minutes = int(minutes_text)
    except ValueError:
        return None
    if hours > 14 or minutes > 59:
        return None
    offset = sign * timedelta(hours=hours, minutes=minutes)
    return dt_timezone(offset), f"UTC{text}"


def _format_offset(dt: datetime) -> str:
    offset = dt.utcoffset() or timedelta(0)
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    hours, minutes = divmod(abs(total_minutes), 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def current_time(timezone: str = "Asia/Shanghai") -> ToolResult:
    tz, display_name = _resolve_timezone(timezone)
    now = _clock(tz)
    weekday = "星期" + _WEEKDAYS[now.weekday()]
    offset = _format_offset(now)

    return ToolResult(
        ok=True,
        content=(
            f"当前时间：{now.strftime('%Y-%m-%d %H:%M:%S')}（{weekday}）\n"
            f"时区：{display_name}（{offset}）\n"
            "来源：运行本程序的服务器系统时钟。"
        ),
        data={
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": weekday,
            "timezone": display_name,
            "utc_offset": offset,
        },
    )


TOOL = Tool(
    name="get_current_time",
    description=(
        "获取指定时区的当前日期、时间和星期。"
        "凡是问题涉及「现在」「今天」「几点」「几号」「星期几」「还有多少天」都必须调用本工具，"
        "因为模型无法知道今天的真实日期。"
        "timezone 默认 Asia/Shanghai；支持 IANA 名称（America/New_York）、"
        "常见城市名（北京、纽约、东京、伦敦）和固定偏移（UTC+8）。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": "IANA 时区名或城市别名，默认 Asia/Shanghai，如 America/New_York。",
            }
        },
        "required": [],
    },
    func=current_time,
    example='{"timezone": "America/New_York"}',
)
