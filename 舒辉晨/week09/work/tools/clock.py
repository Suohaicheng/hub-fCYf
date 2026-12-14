"""
时间工具：查当前时间 / 指定时区 / 相对日期。

为什么值得做成工具：
  模型不知道「今天」是哪天（训练数据有截止时间），也不知道此刻几点。
  用户说「明天下午三点提醒我」，它必须先把这个相对说法换算成具体日期。
  这一步不能靠模型猜，只能问系统时钟。

时区处理的取舍：
  优先用标准库 zoneinfo（需要 tzdata）；Windows 上如果没有 tzdata，
  退回内置的固定偏移表。固定偏移不处理夏令时，所以返回里会明确标注，
  不让模型把「EST」当成「纽约全年都是 -5」。
"""

import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from . import envelope

TAG = "时间"

# 兜底用的固定偏移表（小时）。只覆盖常见时区，不属于这里的时区会走参数错误。
ZONE_OFFSETS = {
    "UTC": 0.0,
    "Asia/Shanghai": 8.0,
    "Asia/Hong_Kong": 8.0,
    "Asia/Singapore": 8.0,
    "Asia/Taipei": 8.0,
    "Asia/Tokyo": 9.0,
    "Asia/Seoul": 9.0,
    "Asia/Bangkok": 7.0,
    "Asia/Kolkata": 5.5,
    "Asia/Dubai": 4.0,
    "Europe/London": 0.0,
    "Europe/Paris": 1.0,
    "Europe/Berlin": 1.0,
    "Europe/Moscow": 3.0,
    "America/New_York": -5.0,
    "America/Chicago": -6.0,
    "America/Denver": -7.0,
    "America/Los_Angeles": -8.0,
    "America/Sao_Paulo": -3.0,
    "Australia/Sydney": 10.0,
    "Pacific/Auckland": 12.0,
}

# 中文口语 -> IANA 名。用户和模型都爱写「北京时间」，不归一就一定查不到。
ZONE_ALIASES = {
    "北京时间": "Asia/Shanghai",
    "中国时间": "Asia/Shanghai",
    "北京": "Asia/Shanghai",
    "上海": "Asia/Shanghai",
    "香港": "Asia/Hong_Kong",
    "新加坡": "Asia/Singapore",
    "东京": "Asia/Tokyo",
    "首尔": "Asia/Seoul",
    "伦敦": "Europe/London",
    "巴黎": "Europe/Paris",
    "纽约": "America/New_York",
    "洛杉矶": "America/Los_Angeles",
    "悉尼": "Australia/Sydney",
    "GMT": "UTC",
    "格林尼治": "UTC",
}

WEEKDAYS = "一二三四五六日"
MAX_OFFSET_DAYS = 3650


def _resolve_zone(name: str):
    """返回 (tzinfo, 说明)。说明非空表示用了固定偏移，需要提示夏令时问题。"""
    key = ZONE_ALIASES.get(name, name)

    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(key), ""
    except Exception:
        pass

    if key in ZONE_OFFSETS:
        hours = ZONE_OFFSETS[key]
        return timezone(timedelta(hours=hours)), "固定偏移，未处理夏令时"

    return None, ""


def get_current_time(timezone_name: str = "Asia/Shanghai", offset_days: int = 0) -> dict:
    """
    timezone_name  时区名，如 Asia/Shanghai / 北京时间 / +08:00
    offset_days    相对今天的天数偏移，明天 = 1，上周 = -7
    """
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    raw_zone = (timezone_name or "Asia/Shanghai").strip()
    try:
        days = int(offset_days)
    except (TypeError, ValueError):
        return envelope.param(
            "get_current_time",
            "offset_days",
            "整数天数，例如 1 表示明天、-7 表示一周前",
            offset_days,
            '{"timezone_name": "Asia/Shanghai", "offset_days": 1}',
            elapsed(),
        )

    if abs(days) > MAX_OFFSET_DAYS:
        return envelope.param(
            "get_current_time",
            "offset_days",
            f"-{MAX_OFFSET_DAYS} 到 {MAX_OFFSET_DAYS} 之间的整数",
            offset_days,
            '{"offset_days": 7}',
            elapsed(),
        )

    # 也接受 +08:00 / -5 这类直接给偏移的写法（模型偶尔会这么传）
    tz = None
    zone_note = ""
    if raw_zone[:3].upper() in ("UTC", "GMT") and len(raw_zone) <= 9:
        tail = raw_zone[3:].strip()
        if tail and (tail[0] in "+-" or tail.lstrip("+-").replace(":", "").isdigit()):
            raw_zone = "UTC" + tail
    if raw_zone.upper().startswith("UTC") and len(raw_zone) > 3:
        tail = raw_zone[3:].lstrip("+")
        try:
            sign = -1 if raw_zone[3:4] == "-" else 1
            hh, _, mm = tail.partition(":")
            tz = timezone(sign * timedelta(hours=int(hh or 0), minutes=int(mm or 0)))
            zone_note = "按传入的固定偏移计算"
        except ValueError:
            tz = None
    if tz is None:
        tz, zone_note = _resolve_zone(raw_zone)

    if tz is None:
        known = "、".join(sorted(ZONE_OFFSETS))
        return envelope.param(
            "get_current_time",
            "timezone_name",
            "IANA 时区名（如 Asia/Shanghai），或 UTC+08:00 这种偏移写法",
            timezone_name,
            f'{{"timezone_name": "Asia/Shanghai"}}。可用时区：{known}',
            elapsed(),
        )

    now = datetime.now(tz) + timedelta(days=days)
    utc = now.astimezone(timezone.utc)
    offset_seconds = int(now.utcoffset().total_seconds()) if now.utcoffset() else 0
    sign = "+" if offset_seconds >= 0 else "-"
    hh, rem = divmod(abs(offset_seconds), 3600)
    offset_text = f"UTC{sign}{hh:02d}:{rem // 60:02d}"

    shift_text = ""
    if days:
        shift_text = f"（{'今天' if days == 0 else ('明天' if days == 1 else ('昨天' if days == -1 else f'{days:+d} 天'))}）"

    headline = f"{now.strftime('%Y-%m-%d %H:%M')} {offset_text}{shift_text}"
    items = [
        f"日期：{now.strftime('%Y-%m-%d')}",
        f"星期：星期{WEEKDAYS[now.weekday()]}",
        f"时区：{raw_zone}（{offset_text}）",
        f"UTC：{utc.strftime('%Y-%m-%d %H:%M')}",
        f"UNIX 时间戳：{int(now.timestamp())}",
    ]
    note = None
    if zone_note:
        note = f"说明：该时区{zone_note}；需要精确的夏令时换算请改用 IANA 时区名。"

    return envelope.ok(
        TAG,
        headline,
        items=items,
        source="本机系统时钟",
        as_of=now.strftime("%Y-%m-%d %H:%M:%S"),
        note=note,
        data={
            "iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "weekday": "星期" + WEEKDAYS[now.weekday()],
            "timezone": raw_zone,
            "offset_seconds": offset_seconds,
            "epoch": int(now.timestamp()),
            "offset_days": days,
        },
        latency_ms=elapsed(),
    )
