"""本地数据层：读记录、日期归一、失败注入。

为什么把「失败注入」放在数据层而不是工具层：
  评测要求「失败是确定的」。靠接口碰巧超时、文件碰巧缺失，同一条题今天过、
  明天不过，基线分就废了。注入让 empty / exec_error / timeout 三态可以随时被制造出来。

注入方式有两种（评测用程序设置，手工 demo 用环境变量）：
  store.set_inject({"daily": "timeout"})
  FIT_FAIL_INJECT=daily:timeout,food:exec_error
"""
from __future__ import annotations

import json
import os
import time
from datetime import date, datetime
from functools import lru_cache

from . import config

# ---------------------------------------------------------------- 失败注入


@lru_cache(maxsize=1)
def _snapshot() -> dict:
    """读一次数据文件并缓存（数据是只读的，不会在运行中变化）。"""
    with open(config.DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


_INJECT: dict[str, str] = {}


def set_inject(mapping: dict[str, str] | None) -> None:
    """程序化设置失败注入，如 {"daily": "exec_error"}。传 None 清空。

    注意：必须同时写进 os.environ。CLI 与 MCP 的工具跑在**子进程**里，
    只改内存里的 _INJECT，子进程完全看不到 —— 失败注入会静默失效，
    评测却照样给出高分。这是跨进程边界最阴的一类 bug：不报错，只是不生效。
    """
    _INJECT.clear()
    _INJECT.update(mapping or {})
    if mapping:
        os.environ["FIT_FAIL_INJECT"] = ",".join(f"{k}:{v}" for k, v in mapping.items())
    else:
        os.environ.pop("FIT_FAIL_INJECT", None)


def _env_inject() -> dict[str, str]:
    """从 FIT_FAIL_INJECT 解析，形如 daily:timeout,food:exec_error。"""
    raw = os.getenv("FIT_FAIL_INJECT", "").strip()
    out: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def injected_error(tool_key: str) -> str | None:
    """该工具这次要被注入成什么失败？没有则 None。"""
    mode = _INJECT.get(tool_key) or _env_inject().get(tool_key)
    if not mode:
        return None
    if mode == "timeout":
        # 真实场景是等 5 秒超时；压测时等 5 秒太贵，这里等一小会儿再报超时，
        # 关键是「模型看到的失败文案」，不是墙上时钟。
        time.sleep(0.6)
    return mode


# ---------------------------------------------------------------- 数据访问


def profile() -> dict:
    return _snapshot()["profile"]


def data_as_of() -> str:
    return _snapshot()["data_as_of"]


def daily_all() -> list[dict]:
    return _snapshot()["daily"]


def workouts_all() -> list[dict]:
    return _snapshot()["workouts"]


def foods_all() -> list[dict]:
    return _snapshot()["foods"]


def daily_by_date(d: date) -> dict | None:
    for row in daily_all():
        if row["date"] == d.isoformat():
            return row
    return None


# ---------------------------------------------------------------- 日期归一


def parse_date(text: object) -> date | None:
    """把用户/模型给的日期串归一成 date。

    只接受 YYYY-MM-DD。刻意不接受 2026/12/01、20261201、12月1日 ——
    这些是「参数陷阱」的原始素材：接口应收紧，并用 param_block 教模型怎么改。
    """
    if isinstance(text, date):
        return text
    s = str(text or "").strip()
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def looks_like_date_text(text: str) -> bool:
    """粗判「这是不是一个日期写法（只是格式不对）」，用于写出更准的错误消息。"""
    s = str(text or "")
    return any(ch.isdigit() for ch in s) and any(sep in s for sep in "/年月.")


def today_anchor() -> date:
    """「今天」= 数据截止日。

    真实系统里是 datetime.now()；这里用数据锚点，保证几个月后重跑，
    「今天体重多少」仍然问得有意义、评测得是同一批数。
    """
    return parse_date(data_as_of()) or date.today()
