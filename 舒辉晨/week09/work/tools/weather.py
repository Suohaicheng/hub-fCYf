"""
天气工具：城市当前天气 + 未来几天预报（Open-Meteo，无需 API Key）。

为什么选 Open-Meteo：
  它把「地理编码 + 预报」两件事都开放了，中文城市名能直接搜到，
  而且不需要注册。教学项目最怕的就是「先申请一个 Key」——学生会卡在这一步。

两个工程细节：
  1. 城市名 -> 经纬度是一次额外请求，做了一层小缓存，
     否则同一座城市连问两次就是四次网络往返；
  2. 城市搜不到要走 empty（换个写法再查），网络不通要走 exec_error
     （换工具或稍后重试），这两种在消息里必须分开说。
"""

import time
from typing import Optional

from . import envelope
from .http import ToolError, get_json

TAG = "天气"

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOURCE = "Open-Meteo"

# WMO 天气现象代码 -> 中文。模型看不懂 61 代表什么，必须在这里翻译。
WMO = {
    0: "晴", 1: "大部晴朗", 2: "多云", 3: "阴",
    45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    56: "冻毛毛雨", 57: "强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "米雪",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "强阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}

_CACHE: dict[str, dict] = {}
_CACHE_TTL = 3600.0


def _describe(code) -> str:
    try:
        return WMO.get(int(code), f"未知天气({code})")
    except (TypeError, ValueError):
        return "未知天气"


def _geocode(city: str) -> Optional[dict]:
    key = city.strip().lower()
    hit = _CACHE.get(key)
    if hit and time.time() - hit["ts"] < _CACHE_TTL:
        return hit["value"]

    data = get_json(
        GEO_URL,
        {"name": city, "count": 1, "language": "zh", "format": "json"},
    )
    results = data.get("results") or []
    value = results[0] if results else None
    _CACHE[key] = {"ts": time.time(), "value": value}
    return value


def get_weather(city: str, days: int = 3) -> dict:
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    name = (city or "").strip()
    if not name:
        return envelope.param(
            "get_weather", "city", "城市名，如 杭州、北京", city,
            '{"city": "杭州", "days": 3}', elapsed(),
        )

    try:
        forecast_days = int(days)
    except (TypeError, ValueError):
        return envelope.param(
            "get_weather", "days", "1 到 7 之间的整数", days,
            '{"city": "杭州", "days": 3}', elapsed(),
        )
    if not 1 <= forecast_days <= 7:
        return envelope.param(
            "get_weather", "days", "1 到 7 之间的整数", days,
            '{"city": "杭州", "days": 3}', elapsed(),
        )

    try:
        place = _geocode(name)
    except ToolError as e:
        return envelope.fail(
            TAG, f"地理编码接口不可用（{e.message}）。",
            next_steps=["稍等几秒重试一次", "确认网络可用", "仍失败就如实告知用户查不到"],
            kind=e.kind, latency_ms=elapsed(),
        )

    if not place:
        return envelope.empty(
            TAG, f"城市「{name}」",
            reasons=["城市名拼写或简称不全", "该地名不在 Open-Meteo 的地理库中"],
            next_steps=[
                "换用更完整的城市名，例如把「杭」改成「杭州」",
                "同名地名加省份，例如「朝阳 辽宁」",
                "仍查不到就如实告知用户",
            ],
            latency_ms=elapsed(),
        )

    try:
        data = get_json(
            FORECAST_URL,
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                           "weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                         "precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": forecast_days,
            },
        )
    except ToolError as e:
        return envelope.fail(
            TAG, f"预报接口没有返回数据（{e.message}）。",
            next_steps=["重试一次", "仍失败就换用其他信息来源，或如实告知"],
            kind=e.kind, latency_ms=elapsed(),
        )

    current = data.get("current") or {}
    daily = data.get("daily") or {}
    tz = data.get("timezone") or place.get("timezone") or ""
    where = " ".join(
        str(x) for x in [place.get("name"), place.get("admin1"), place.get("country")] if x
    )

    temp = current.get("temperature_2m")
    feels = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    wind = current.get("wind_speed_10m")
    desc = _describe(current.get("weather_code"))

    headline = f"{where} {desc} {temp}℃" if temp is not None else f"{where} 天气"

    items = []
    if temp is not None:
        items.append(f"气温 {temp}℃（体感 {feels}℃）" if feels is not None else f"气温 {temp}℃")
    if humidity is not None:
        items.append(f"湿度 {humidity}%")
    if wind is not None:
        items.append(f"风速 {wind} km/h")
    if current.get("time"):
        items.append(f"观测时间 {current['time']}")

    lines = []
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    pops = daily.get("precipitation_probability_max") or []
    for i, date in enumerate(dates[:forecast_days]):
        hi = highs[i] if i < len(highs) else "?"
        lo = lows[i] if i < len(lows) else "?"
        pop = pops[i] if i < len(pops) else None
        code = codes[i] if i < len(codes) else None
        pop_text = "" if pop is None else f"，降水概率 {pop}%"
        lines.append(f"{date} {_describe(code)} {lo}~{hi}℃{pop_text}")

    return envelope.ok(
        TAG,
        headline,
        items=items,
        lines=lines,
        source=f"{SOURCE}（预报模型，非实况观测站）",
        as_of=current.get("time") or "",
        note=f"时区：{tz}；预报会随时更新，回答时请说明这是预报而非确定结果。",
        data={
            "city": place.get("name"),
            "admin": place.get("admin1"),
            "country": place.get("country"),
            "latitude": place.get("latitude"),
            "longitude": place.get("longitude"),
            "timezone": tz,
            "current": current,
            "daily": {k: v for k, v in daily.items() if k != "time"},
            "dates": dates,
            "days": forecast_days,
        },
        latency_ms=elapsed(),
    )
