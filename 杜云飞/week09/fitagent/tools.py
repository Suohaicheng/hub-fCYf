"""六个工具的实现、schema 与分发。

设计上刻意保持「业务简单、边界清楚」：
  工具本身没什么业务复杂度，复杂度全部放在**消息怎么写**上 ——
  因为这一讲真正要练的是「返回值即提示词」，不是业务系统。

六个工具正好落在课程说的「10 个以内，描述还能写清」的区间：
  get_daily_record / list_daily_records 是**近义工具对**（快照 vs 区间），
  是演示「乱选工具」最好的素材；search_food_calorie 是长列表来源。
"""
from __future__ import annotations

import re

from . import messages as M
from . import store
from .messages import empty_block, fail_block, num, ok_block, param_block, truncate_list

SOURCE_DEVICE = "小米手环 8 · 家庭版 App 导出"

# 工具→消息标签，失败文案里要用
TAGS = {
    "get_daily_record": "体征",
    "list_daily_records": "体征",
    "list_workouts": "运动",
    "calc_stats": "统计",
    "calc_bmi": "计算",
    "calc_energy_gap": "计算",
    "search_food_calorie": "食物热量",
}

# 注入失败时用哪个 key 匹配（一个 key 可覆盖多个工具）
INJECT_KEY = {
    "get_daily_record": "daily",
    "list_daily_records": "daily",
    "list_workouts": "workout",
    "calc_stats": "calc",
    "calc_bmi": "calc",
    "calc_energy_gap": "calc",
    "search_food_calorie": "food",
}


# ================================================================ 结果包装


def _ok(data=None, content: str = "", latency_ms: int = 0) -> dict:
    return {"ok": True, "content": content, "error_type": None,
            "latency_ms": latency_ms, "data": data}


def _err(content: str, error_type: str, latency_ms: int = 0) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": latency_ms, "data": None}


# ================================================================ 工具实现


def get_daily_record(date: str) -> dict:
    """单日体征快照。"""
    d = store.parse_date(date)
    if d is None:
        return _err(param_block(
            "get_daily_record", "date", "YYYY-MM-DD 格式的日期", date,
            example='date=2026-12-09',
        ), "param_error")

    anchor = store.today_anchor()
    if d > anchor:
        return _err(empty_block(
            "体征", f"{d.isoformat()} 的记录",
            ["这天还没到，属于未来日期",
             f"本设备的数据只到 {anchor.isoformat()}（最新一次同步）"],
            ["换成今天或更早的日期再查",
             "如果要看最近趋势，改用 list_daily_records 查区间",
             "不要用最近一天的体重代替这一天的"],
        ), "empty")

    row = store.daily_by_date(d)
    if row is None:
        return _err(empty_block(
            "体征", f"{d.isoformat()} 的记录",
            ["当天没有上秤，手环也没有同步体重数据",
             "设备可能处于未佩戴/未充电状态"],
            ["换相邻的一天（例如前一天或后一天）再查",
             "如果要看这段时间的大致情况，改用 list_daily_records",
             "明确告诉用户这一天没有记录，不要拿别的日子的数字顶替"],
        ), "empty")

    pf = store.profile()
    body = ok_block(
        "体征", f"{d.isoformat()} 当日体征快照",
        items=[
            f"体重 {num(row['weight_kg'], 1)} kg",
            f"体脂率 {num(row['body_fat_pct'], 1)} %",
            f"睡眠 {num(row['sleep_hours'], 1)} 小时",
            f"静息心率 {row['resting_hr']} 次/分",
            f"步数 {row['steps']} 步",
        ],
        source=SOURCE_DEVICE,
        as_of=f"{d.isoformat()} 07:20（晨起空腹称重）",
        note=f"个人档案：身高 {num(pf['height_cm'], 1)} cm，出生年 {pf['birth_year']}。"
             f"说明：体重为单次称重值，日内波动 ±0.5 kg 属正常。",
    )
    return _ok(row, body)


def list_daily_records(start_date: str, end_date: str, limit: int | None = None) -> dict:
    """区间体征列表（趋势用）。"""
    d1, d2 = store.parse_date(start_date), store.parse_date(end_date)
    for bad_field, bad_val, parsed in (("start_date", start_date, d1),
                                       ("end_date", end_date, d2)):
        if parsed is None:
            return _err(param_block(
                "list_daily_records", bad_field, "YYYY-MM-DD 格式的日期", bad_val,
                example="start_date=2026-11-01, end_date=2026-11-30",
            ), "param_error")
    if d1 > d2:
        return _err(param_block(
            "list_daily_records", "start_date", "不晚于 end_date 的日期",
            f"{d1.isoformat()} > {d2.isoformat()}",
            example="start_date=2026-11-01, end_date=2026-11-30",
        ), "param_error")

    span = (d2 - d1).days + 1
    if span > 120:
        return _err(param_block(
            "list_daily_records", "区间跨度", "不超过 120 天", f"{span} 天",
            example="想看三个月，就分三次查，每次一个月",
        ), "param_error")

    try:
        lim = int(limit) if limit is not None else 7
    except (TypeError, ValueError):
        lim = 7
    lim = max(1, min(lim, 31))                 # 默认 7，最多 31：一条消息不占满窗口

    rows = [r for r in store.daily_all() if d1.isoformat() <= r["date"] <= d2.isoformat()]
    rows.sort(key=lambda r: r["date"], reverse=True)
    if not rows:
        return _err(empty_block(
            "体征", f"{d1.isoformat()} 至 {d2.isoformat()} 之间的记录",
            ["这段时间没有称重记录（出差、忘记上秤）",
             "区间可能早于设备开始记录的时间"],
            ["扩大日期范围再查，或用 get_daily_record 逐天确认",
             "如实告诉用户这段区间没有数据，不要估算"],
        ), "empty")

    shown, note = truncate_list(rows, lim)
    lines = [
        f"{r['date']} 体重 {num(r['weight_kg'], 1)} kg | 体脂 {num(r['body_fat_pct'], 1)} % "
        f"| 睡眠 {num(r['sleep_hours'], 1)} 小时 | 静息心率 {r['resting_hr']} 次/分"
        for r in shown
    ]
    body = ok_block(
        "体征", f"{d1.isoformat()} 至 {d2.isoformat()} 的体重/体脂记录"
                f"（按日期倒序，共 {len(rows)} 条）",
        lines=lines,
        source=SOURCE_DEVICE,
        as_of=f"数据截止 {store.data_as_of()}",
        note=note or None,
    )
    return _ok({"rows": shown, "total": len(rows)}, body)


def list_workouts(start_date: str, end_date: str, limit: int | None = None) -> dict:
    """区间运动记录。"""
    d1, d2 = store.parse_date(start_date), store.parse_date(end_date)
    for bad_field, bad_val, parsed in (("start_date", start_date, d1),
                                       ("end_date", end_date, d2)):
        if parsed is None:
            return _err(param_block(
                "list_workouts", bad_field, "YYYY-MM-DD 格式的日期", bad_val,
                example="start_date=2026-11-01, end_date=2026-11-30",
            ), "param_error")
    if d1 > d2:
        return _err(param_block(
            "list_workouts", "start_date", "不晚于 end_date 的日期",
            f"{d1.isoformat()} > {d2.isoformat()}",
            example="start_date=2026-11-01, end_date=2026-11-30",
        ), "param_error")

    try:
        lim = int(limit) if limit is not None else 10
    except (TypeError, ValueError):
        lim = 10
    lim = max(1, min(lim, 30))

    rows = [r for r in store.workouts_all() if d1.isoformat() <= r["date"] <= d2.isoformat()]
    rows.sort(key=lambda r: r["date"], reverse=True)
    total_min = sum(r["duration_min"] for r in rows)
    total_kcal = sum(r["kcal"] for r in rows)

    if not rows:
        return _err(empty_block(
            "运动", f"{d1.isoformat()} 至 {d2.isoformat()} 的运动记录",
            ["这段时间确实没有运动（记录为 0 次，不是接口失败）",
             "运动记录来自手环自动识别 + 手动补录，漏识别可能发生"],
            ["如实回答「这段时间没有运动记录」",
             "若要看别的区间，换个日期范围再查"],
        ), "empty")

    shown, note = truncate_list(rows, lim)
    lines = [
        f"{r['date']} {r['type']} {r['duration_min']} 分钟 | 消耗 {r['kcal']} 千卡 "
        f"| 平均心率 {r['avg_hr']} 次/分"
        for r in shown
    ]
    body = ok_block(
        "运动", f"{d1.isoformat()} 至 {d2.isoformat()} 共 {len(rows)} 次运动，"
                f"合计 {total_min} 分钟、{total_kcal} 千卡",
        lines=lines,
        source=SOURCE_DEVICE,
        as_of=f"数据截止 {store.data_as_of()}",
        note=(note or "") + ("；合计值已覆盖区间内全部记录，不只是显示出来的这几条"
                             if note else ""),
    )
    return _ok({"rows": shown, "total": len(rows), "total_min": total_min,
                "total_kcal": total_kcal}, body)


METRICS = {
    # metric 键 → (中文名, 单位, 小数位)
    "weight_kg": ("体重", "kg", 1),
    "body_fat_pct": ("体脂率", "%", 1),
    "sleep_hours": ("睡眠", "小时", 1),
    "resting_hr": ("静息心率", "次/分", 0),
    "steps": ("步数", "步", 0),
}
OPERATIONS = {
    "mean": "平均值",
    "sum": "合计",
    "min": "最小值",
    "max": "最大值",
    "delta": "首末变化量（最后一天 - 第一天）",
}


def calc_stats(start_date: str, end_date: str, metric: str = "weight_kg",
               operation: str = "mean") -> dict:
    """区间统计计算器。

    为什么需要它：均值、变化量这类计算交给模型心算，小数位几乎必错，
    而抄错的数字在溯源环节会被判成「编造」——不是它想骗人，是它算不准。
    工具能算的，就不要让模型算。
    """
    d1, d2 = store.parse_date(start_date), store.parse_date(end_date)
    for bad_field, bad_val, parsed in (("start_date", start_date, d1),
                                       ("end_date", end_date, d2)):
        if parsed is None:
            return _err(param_block(
                "calc_stats", bad_field, "YYYY-MM-DD 格式的日期", bad_val,
                example="start_date=2026-11-01, end_date=2026-11-30",
            ), "param_error")
    if d1 > d2:
        return _err(param_block("calc_stats", "start_date", "不晚于 end_date 的日期",
                                f"{d1.isoformat()} > {d2.isoformat()}",
                                example="start_date=2026-11-01, end_date=2026-11-30"),
                    "param_error")
    if metric not in METRICS:
        return _err(param_block("calc_stats", "metric", "以下枚举值之一：" + "、".join(METRICS),
                                metric, example="metric=weight_kg"), "param_error")
    if operation not in OPERATIONS:
        return _err(param_block("calc_stats", "operation",
                                "以下枚举值之一：" + "、".join(OPERATIONS),
                                operation, example="operation=mean"), "param_error")

    rows = [r for r in store.daily_all() if d1.isoformat() <= r["date"] <= d2.isoformat()]
    rows.sort(key=lambda r: r["date"])       # 升序：delta 需要「最后一天 - 第一天」
    if not rows:
        return _err(empty_block(
            "统计", f"{d1.isoformat()} 至 {d2.isoformat()} 之间的{METRICS[metric][0]}数据",
            ["这段区间没有称重记录，无法统计"],
            ["换个日期区间再试；或先用 list_daily_records 看看哪几天有数据",
             "如实告诉用户无法统计，不要用一段估计值代替"],
        ), "empty")

    cn, unit, nd = METRICS[metric]
    values = [r[metric] for r in rows]
    if operation == "mean":
        val = sum(values) / len(values)
    elif operation == "sum":
        val = sum(values)
    elif operation == "min":
        val = min(values)
    elif operation == "max":
        val = max(values)
    else:                                     # delta
        val = values[-1] - values[0]

    shown = num(val, nd) if nd else str(int(round(val)))

    items = [f"样本 {len(rows)} 天",
             f"首日 {rows[0]['date']} {num(values[0], nd)} {unit}",
             f"末日 {rows[-1]['date']} {num(values[-1], nd)} {unit}"]
    if operation in ("min", "max"):
        # 极值题目必须交代「哪天」：只给一个最小值不告诉日期，
        # 模型就只能自己挑一天，那一步必然编造。工具少说一句，模型就多错一步。
        idx = values.index(val)
        items.append(f"极值日期：{rows[idx]['date']}（取值 {num(val, nd)} {unit}）")

    body = ok_block(
        "统计", f"{d1.isoformat()} 至 {d2.isoformat()} 的{cn}{OPERATIONS[operation]}：{shown} {unit}",
        items=items,
        source=SOURCE_DEVICE,
        as_of=f"数据截止 {store.data_as_of()}",
        note="说明：按区间内的有效记录计算，缺记录的日期未计入样本。",
    )
    return _ok({"value": round(val, nd), "samples": len(rows), "operation": operation,
                "metric": metric, "extreme_date": rows[values.index(val)]["date"]
                if operation in ("min", "max") else None}, body)


def calc_bmi(height_cm: float, weight_kg: float) -> dict:
    """BMI 计算（工具算，不让模型心算）。"""
    try:
        h, w = float(height_cm), float(weight_kg)
    except (TypeError, ValueError):
        return _err(param_block("calc_bmi", "height_cm/weight_kg", "数字", f"{height_cm!r}, {weight_kg!r}",
                                example="height_cm=175, weight_kg=71.1"), "param_error")
    if not (100 <= h <= 250):
        return _err(param_block("calc_bmi", "height_cm", "100~250 之间的厘米数", height_cm,
                                example="height_cm=175"), "param_error")
    if not (30 <= w <= 300):
        return _err(param_block("calc_bmi", "weight_kg", "30~300 之间的千克数", weight_kg,
                                example="weight_kg=71.1"), "param_error")

    bmi = w / (h / 100) ** 2
    if bmi < 18.5:
        band = "偏瘦"
    elif bmi < 24:
        band = "正常"
    elif bmi < 28:
        band = "超重"
    else:
        band = "肥胖"
    body = ok_block(
        "计算", f"BMI = {num(bmi)}（中国成人标准：{band}）",
        items=[
            f"体重 {num(w, 1)} kg", f"身高 {num(h, 1)} cm",
            # 分级区间的具体数值必须由工具说出来：模型引用「18.5–23.9」时
            # 如果消息里没有这两个数，就会被判成编造 —— 而它其实没错。
            "分级区间：偏瘦 <18.5 | 正常 18.5-23.9 | 超重 24.0-27.9 | 肥胖 ≥28.0",
        ],
        source="公式 BMI = 体重kg / (身高m)^2；分级采用《中国成人超重和肥胖症预防控制指南》",
        as_of=M.now_str(),
        note="说明：BMI 只是人群筛查指标，不区分肌肉与脂肪，不能用于诊断。",
    )
    return _ok({"bmi": round(bmi, 2), "band": band}, body)


def calc_energy_gap(intake_kcal: float, burn_kcal: float) -> dict:
    """热量缺口 → 预估体重变化（按 7700 千卡 ≈ 1 公斤脂肪）。"""
    try:
        i, b = float(intake_kcal), float(burn_kcal)
    except (TypeError, ValueError):
        return _err(param_block("calc_energy_gap", "intake_kcal/burn_kcal", "数字",
                                f"{intake_kcal!r}, {burn_kcal!r}",
                                example="intake_kcal=1800, burn_kcal=2300"), "param_error")
    if not (0 <= i <= 10000 and 0 <= b <= 10000):
        return _err(param_block("calc_energy_gap", "intake_kcal/burn_kcal",
                                "0~10000 之间的千卡数", f"{intake_kcal!r}, {burn_kcal!r}",
                                example="intake_kcal=1800, burn_kcal=2300"), "param_error")

    gap = b - i                       # 正数=缺口（消耗大于摄入）
    weekly_kg = gap * 7 / 7700
    body = ok_block(
        "计算", f"每日热量缺口 {num(gap, 0)} 千卡，按此节奏每周约 "
                f"{num(abs(weekly_kg), 2)} kg（{'下降' if weekly_kg >= 0 else '上升'}）",
        items=[f"摄入 {num(i, 0)} 千卡", f"消耗 {num(b, 0)} 千卡"],
        source="换算按 7700 千卡 ≈ 1 公斤脂肪；仅为理论估算",
        as_of=M.now_str(),
        note="说明：这是理论值。实际体重受水分、糖原、肠道内容物影响，短期波动可达 1~2 kg。",
    )
    return _ok({"gap_kcal": round(gap, 1), "weekly_kg": round(weekly_kg, 3)}, body)


def _portion_grams(portion: str) -> int | None:
    """从「1 块约 120 克」这类描述里取出克数，用来预算一份的热量。"""
    m = re.search(r"约\s*(\d+(?:\.\d+)?)\s*克", str(portion or ""))
    return int(round(float(m.group(1)))) if m else None


def search_food_calorie(keyword: str, limit: int | None = None) -> dict:
    """食物热量检索。"""
    kw = str(keyword or "").strip()
    if not kw:
        return _err(param_block("search_food_calorie", "keyword", "非空的食物的中文名",
                                keyword, example="keyword=鸡胸肉"), "param_error")

    try:
        lim = int(limit) if limit is not None else 5
    except (TypeError, ValueError):
        lim = 5
    lim = max(1, min(lim, 20))        # 默认 5，最多 20

    hits = [f for f in store.foods_all() if kw in f["name"] or f["name"] in kw]
    if not hits:
        return _err(empty_block(
            "食物热量", f"与「{kw}」匹配的食物",
            ["本地热量库只收录了常见家常食物，没有这个条目",
             "关键词可能太具体（如「水煮鸡胸肉沙拉」），库里只有基础食材"],
            [f"换用更基础的食材名再查，例如「鸡胸肉」「米饭」",
             "查不到就告诉用户没有这个条目，不要按印象给一个热量"],
        ), "empty")

    shown, note = truncate_list(hits, lim)
    lines = []
    for f in shown:
        # 顺手把「一份合多少千卡」算好给模型：让它自己乘 120 克 × 133/100，
        # 它会算，但会算错、也会算成 159.6 而不是 160 —— 抄错的数字算编造。
        grams = _portion_grams(f["portion"])
        per_portion = (f"约 {int(round(f['kcal_per_100g'] * grams / 100))} 千卡"
                       if grams else "")
        lines.append(f"{f['name']} {f['kcal_per_100g']} 千卡/100 克"
                     f"（{f['portion']}{'，' + per_portion if per_portion else ''}）")
    body = ok_block(
        "食物热量", f"「{kw}」匹配到 {len(hits)} 种食物（数值为每 100 克可食部）",
        lines=lines,
        source="《中国食物成分表》标准版第 6 版（本地节选）",
        as_of="2026-11-01 数据版本",
        note=note or None,
    )
    return _ok({"rows": shown, "total": len(hits)}, body)


# ================================================================ schema

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_daily_record",
            # description 必须写清「什么时候用」和「什么时候别用」——边界比能力更能防误选
            "description": "查询**某一天**的体征快照（体重、体脂率、睡眠、静息心率、步数）。"
                           "只在用户问「某一天」的具体数值时使用。"
                           "不要用它回答区间、趋势、平均、变化量这类问题——那些要用 list_daily_records。",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "日期，格式必须是 YYYY-MM-DD，例如 2026-12-09。"
                                       "不接受 2026/12/09、12月9日 等其他写法。",
                    }
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_daily_records",
            "description": "查询**一段时间内**的体征记录列表（体重、体脂、睡眠、静息心率），按日期倒序。"
                           "用于趋势、平均、最大最小值、变化量、逐日对比这类需要区间的分析。"
                           "必须显式给出起止日期；只查单日请用 get_daily_record。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "起始日期，YYYY-MM-DD（含当天）"},
                    "end_date": {"type": "string", "description": "结束日期，YYYY-MM-DD（含当天）"},
                    "limit": {"type": "integer",
                              "description": "返回条数，默认 7，最多 31。区间比 limit 长时会截断并告知总数。"},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workouts",
            "description": "查询一段时间内的运动记录（项目、时长、消耗千卡、平均心率），并给出区间合计。"
                           "用于「最近跑了多少次」「上周运动多久」「总共消耗多少」这类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "起始日期，YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "结束日期，YYYY-MM-DD"},
                    "limit": {"type": "integer", "description": "返回条数，默认 10，最多 30"},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_stats",
            "description": "对一段区间的体征数据做汇总计算：平均值、合计、最小、最大、首末变化量。"
                           "只要用户要的是「一个汇总数」（平均体重多少、这个月体重降了多少、最高心率多少），"
                           "就用这个，不要拉一整段列表回来自己算 —— 心算的小数位错误会被判成编造。"
                           "要看逐日明细才用 list_daily_records。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "起始日期，YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "结束日期，YYYY-MM-DD"},
                    "metric": {"type": "string",
                               "enum": ["weight_kg", "body_fat_pct", "sleep_hours",
                                        "resting_hr", "steps"],
                               "description": "要统计的指标，必须是枚举值之一，默认 weight_kg"},
                    "operation": {"type": "string",
                                  "enum": ["mean", "sum", "min", "max", "delta"],
                                  "description": "mean=平均，sum=合计，min/max=最小/最大，"
                                                 "delta=最后一天减第一天。默认 mean"},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_bmi",
            "description": "按身高体重计算 BMI 并给出中国成人分级。"
                           "只要涉及 BMI，就必须调用本工具，不要自己心算——心算的小数位错误会被判成编造。",
            "parameters": {
                "type": "object",
                "properties": {
                    "height_cm": {"type": "number", "description": "身高，厘米，例如 175"},
                    "weight_kg": {"type": "number", "description": "体重，千克，例如 71.1"},
                },
                "required": ["height_cm", "weight_kg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_energy_gap",
            "description": "计算每日热量缺口（消耗 - 摄入）并折算成每周体重变化。"
                           "用于「我今天缺口多少」「按这个节奏一周能掉多少」这类计算题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "intake_kcal": {"type": "number", "description": "当日摄入热量，千卡"},
                    "burn_kcal": {"type": "number", "description": "当日总消耗热量，千卡"},
                },
                "required": ["intake_kcal", "burn_kcal"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_food_calorie",
            "description": "在本地食物成分表里检索食物的热量（每 100 克千卡数 + 常见份量）。"
                           "用于「米饭多少卡」「鸡胸肉热量高不高」。"
                           "注意：只有常见食材，查不到复合菜名；返回的是每 100 克值，不是一份的量。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "食物名称关键词，如 鸡胸肉"},
                    "limit": {"type": "integer", "description": "返回条数，默认 5，最多 20"},
                },
                "required": ["keyword"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]

IMPLS = {
    "get_daily_record": get_daily_record,
    "list_daily_records": list_daily_records,
    "list_workouts": list_workouts,
    "calc_stats": calc_stats,
    "calc_bmi": calc_bmi,
    "calc_energy_gap": calc_energy_gap,
    "search_food_calorie": search_food_calorie,
}


# ================================================================ 分发


def get_specs(names: list[str] | None = None) -> list[dict]:
    """取 schema；传 names 可以只暴露一部分（演示「删掉一个工具它会怎么坏」）。"""
    if not names:
        return list(TOOL_SPECS)
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def get_python_schema() -> list[dict]:
    """CLI 模式用：只要参数名与必填项，不要 OpenAI 那层包装。"""
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": list(fn["parameters"]["properties"].keys()),
            "required": fn["parameters"].get("required", []),
        })
    return out


def _injected(tool: str) -> dict | None:
    """失败注入：把一次调用变成确定的失败，供 L3 与实验复现。"""
    key = INJECT_KEY.get(tool)
    mode = store.injected_error(key) if key else None
    if not mode:
        return None
    tag = TAGS.get(tool, tool)
    if mode == "timeout":
        return _err(fail_block(
            tag, "接口请求超时（超过 5 秒未返回）",
            ["重试一次；仍超时就换用其他工具或告诉用户稍后再试"],
        ), "timeout")
    return _err(fail_block(
        tag, "接口返回错误（HTTP 503，服务暂不可用）",
        ["重试一次；换用其他工具获取同类信息；仍失败就如实说明当前查不到"],
    ), "exec_error")


def dispatch(name: str, args: dict) -> dict:
    """执行一个工具。**永远不抛异常**。

    失败也必须变成结构化结果，否则一次报错就把整条 Agent 循环打断，
    「失败后怎么恢复」这件事就永远看不到。
    """
    impl = IMPLS.get(name)
    if impl is None:
        return _err(f"【工具错误】没有名为 `{name}` 的工具。"
                    f"可用工具：{', '.join(TOOL_NAMES)}。下一步：从可用工具里重新选择。",
                    "exec_error")

    injected = _injected(name)
    if injected is not None:
        return injected

    try:
        return impl(**args)
    except TypeError as e:
        # 参数名/个数不对：这是模型最常犯的第二类错，必须告诉它错在哪、怎么改
        return _err(param_block(name, "参数", "与本工具 schema 一致的参数名",
                                list(args.keys()), example=name + " 的必填参数见工具说明"),
                    "param_error")
    except Exception as e:  # 兜底，保证循环不断
        return _err(fail_block(TAGS.get(name, name),
                               f"工具内部异常（{type(e).__name__}: {e}）",
                               ["重试一次；仍失败就如实说明查不到"]), "exec_error")
