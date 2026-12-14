"""
工作日计算模块。

优先使用 chinesecalendar 判定中国法定节假日与调休；
若库未安装、或目标年份未被收录，自动回退到「周一到周五」。

⚠ 关于 engine 字段（2026-12-10 修正）：
  旧版 engine 只看「库装没装」，不看「这次真的用上了没有」。
  于是 2028 年这种超出库覆盖范围的月份，会静默按「周一到周五」算，
  却依然报告 engine=chinese_calendar —— 对报销金额来说这是致命的。
  现在 engine 反映**本次计算实际使用的引擎**，并且逐月写入 warning。
"""

from __future__ import annotations

import calendar
from datetime import date
from typing import List

try:
    # 包名 chinesecalendar，导入名 chinese_calendar
    from chinese_calendar import is_workday, get_holidays  # type: ignore
    _HAS_CN_CALENDAR = True
except Exception:  # pragma: no cover
    _HAS_CN_CALENDAR = False

ENGINE_CN = "chinese_calendar"
ENGINE_FALLBACK = "weekday_only"

FALLBACK_WARNING = "该月未使用中国法定节假日日历，工作日为「周一到周五」估算值，可能与真实考勤不符"


def _month_range(year: int, month: int) -> List[date]:
    last_day = calendar.monthrange(year, month)[1]
    return [date(year, month, d) for d in range(1, last_day + 1)]


def _calendar_covers(year: int, month: int) -> bool:
    """
    该月是否被 chinese_calendar 真正覆盖。

    库对未收录年份会抛 NotImplementedError；只要该月第一天抛了，
    说明整月都不可用，直接判定为「需要回退」，避免逐日 try/except 把问题掩盖掉。
    """
    if not _HAS_CN_CALENDAR:
        return False
    try:
        is_workday(date(year, month, 1))
        return True
    except NotImplementedError:
        return False


def count_workdays_ex(year: int, month: int) -> tuple[int, str]:
    """返回 (工作日天数, 实际使用的引擎)。"""
    if not (1 <= month <= 12):
        raise ValueError(f"month 必须在 1-12 之间，收到 {month}")

    covered = _calendar_covers(year, month)
    cnt = 0
    for d in _month_range(year, month):
        if covered:
            cnt += 1 if is_workday(d) else 0
        elif d.weekday() < 5:
            cnt += 1
    return cnt, (ENGINE_CN if covered else ENGINE_FALLBACK)


def count_workdays(year: int, month: int) -> int:
    """返回指定月份的工作日天数（保留旧接口）。"""
    return count_workdays_ex(year, month)[0]


def count_workdays_str(month_str: str) -> int:
    """month_str 形如 '2026-08'。"""
    y, m = _parse_month(month_str)
    return count_workdays(y, m)


def _parse_month(month_str: str) -> tuple[int, int]:
    parts = month_str.strip().split("-")
    if len(parts) != 2:
        raise ValueError(f"月份格式错误：{month_str}，应为 YYYY-MM")
    try:
        y, m = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"月份格式错误：{month_str}，年份与月份必须是整数")
    if not (1900 <= y <= 2100 and 1 <= m <= 12):
        raise ValueError(f"月份超出支持范围：{month_str}")
    return y, m


def workday_detail(months: List[str], daily_amount: float) -> dict:
    """
    批量计算并汇总。返回：
      {
        "detail": [{"month": "2026-08", "workdays": 21, "subtotal": 4200.0,
                    "engine": "chinese_calendar", "warning": None}, ...],
        "total": 8400.0,
        "engine": "chinese_calendar" | "weekday_only",   # 以最差的一个月份为准
        "warning": None | "存在未覆盖的月份……"
      }
    """
    detail = []
    total = 0.0
    engines = set()
    for m in months:
        y, mo = _parse_month(m)
        days, eng = count_workdays_ex(y, mo)
        engines.add(eng)
        sub = round(days * float(daily_amount), 2)
        total += sub
        item = {"month": m, "workdays": days, "subtotal": sub, "engine": eng}
        if eng != ENGINE_CN:
            item["warning"] = FALLBACK_WARNING
        detail.append(item)

    overall = ENGINE_CN if engines == {ENGINE_CN} else ENGINE_FALLBACK
    return {
        "detail": detail,
        "total": round(total, 2),
        "engine": overall,
        "warning": None if overall == ENGINE_CN else
                   "存在未被节假日日历覆盖的月份，工作日为估算值，请勿直接用于正式报销",
    }


if __name__ == "__main__":
    # 手工验证
    for m in ("2026-08", "2026-09", "2026-10", "2027-10", "2028-10"):
        d = workday_detail([m], 200)
        it = d["detail"][0]
        print(f"{m}: {it['workdays']:>2} 天  小计 {it['subtotal']:>7}  engine={it['engine']}"
              + (f"  ⚠ {it['warning']}" if it.get("warning") else ""))
    print(workday_detail(["2026-08", "2026-09"], 200))
