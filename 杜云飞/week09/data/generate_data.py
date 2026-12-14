"""生成 FitAgent 的本地数据（确定性随机，可复现）。

为什么不直接写死一份 JSON：
  评测要求「同一条题今天过、明天还过」。数据必须每次生成都完全一致，
  否则基线分会被数据漂移污染。这里固定 seed 与 anchor（数据截止日），
  换机器、换时间重跑，得到的 records.json 逐字节一致。

用法：
  python data/generate_data.py
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

# 数据截止日（含）：日期生成的锚点，不跟随系统时间，保证可复现
ANCHOR = date(2026, 12, 9)
DAYS = 100                      # 覆盖 100 天，足够回答「最近三个月」「上上个月」
SEED = 20261209                 # 固定种子

# 运动类型 → 每分钟大致消耗（kcal/min·70kg 参考值），仅用于生成合理数据
WORKOUT_TYPES = {
    "跑步": (6.0, 9.5),        # 分钟消耗区间
    "力量训练": (4.0, 6.5),
    "游泳": (7.0, 10.0),
    "骑行": (5.0, 8.0),
    "瑜伽": (2.5, 4.0),
    "羽毛球": (5.5, 8.0),
}

# 食物热量库：每 100 克的千卡数 + 一份的常见重量
FOODS = [
    ("米饭", 116, "1 碗约 150 克"),
    ("馒头", 223, "1 个约 100 克"),
    ("全麦面包", 246, "1 片约 35 克"),
    ("燕麦片", 389, "1 份约 40 克"),
    ("鸡胸肉", 133, "1 块约 120 克"),
    ("鸡腿肉", 181, "1 只约 100 克"),
    ("牛里脊", 107, "1 份约 100 克"),
    ("猪五花肉", 518, "1 份约 100 克"),
    ("三文鱼", 139, "1 份约 100 克"),
    ("鸡蛋", 144, "1 个约 50 克"),
    ("牛奶", 54, "1 盒约 250 克"),
    ("无糖酸奶", 72, "1 杯约 150 克"),
    ("豆浆", 31, "1 杯约 250 克"),
    ("西兰花", 33, "1 份约 100 克"),
    ("生菜", 13, "1 份约 100 克"),
    ("番茄", 15, "1 个约 150 克"),
    ("黄瓜", 16, "1 根约 200 克"),
    ("土豆", 81, "1 个约 150 克"),
    ("红薯", 106, "1 个约 200 克"),
    ("玉米", 112, "1 根约 150 克"),
    ("香蕉", 93, "1 根约 120 克"),
    ("苹果", 53, "1 个约 200 克"),
    ("橙子", 48, "1 个约 200 克"),
    ("蓝莓", 57, "1 盒约 125 克"),
    ("坚果混合", 607, "1 小把约 25 克"),
    ("花生酱", 600, "1 勺约 15 克"),
    ("橄榄油", 899, "1 勺约 10 克"),
    ("可乐", 43, "1 罐约 330 克"),
    ("黑咖啡", 2, "1 杯约 240 克"),
    ("奶茶", 78, "1 杯约 500 克"),
    ("火锅底料", 520, "1 份约 50 克"),
    ("薯片", 536, "1 包约 70 克"),
    ("巧克力", 546, "1 板约 50 克"),
    ("冰淇淋", 207, "1 支约 100 克"),
    ("白粥", 46, "1 碗约 250 克"),
    ("炒饭", 188, "1 份约 250 克"),
    ("兰州拉面", 130, "1 碗约 400 克"),
    ("汉堡", 249, "1 个约 200 克"),
    ("炸鸡", 279, "1 份约 150 克"),
    ("沙拉（油醋汁）", 85, "1 份约 200 克"),
]


def build_daily(rng: random.Random) -> list[dict]:
    """逐日生成体征记录：体重缓慢下降 + 噪声，少量日期缺记录（没称重）。"""
    rows: list[dict] = []
    start = ANCHOR - timedelta(days=DAYS - 1)
    weight = 78.4          # 起始体重
    for i in range(DAYS):
        d = start + timedelta(days=i)
        # 每周约 -0.25kg 的下降趋势，加一点日常波动
        weight += -0.036 + rng.gauss(0, 0.28)

        # 约 9% 的日子没称重（出差、忘记），这些日子在数据里就是「没有记录」
        if rng.random() < 0.09:
            continue

        body_fat = 24.8 - (78.4 - weight) * 0.55 + rng.gauss(0, 0.5)
        rows.append({
            "date": d.isoformat(),
            "weight_kg": round(weight, 1),
            "body_fat_pct": round(max(body_fat, 12.0), 1),
            "sleep_hours": round(min(max(rng.gauss(7.1, 0.9), 4.0), 9.5), 1),
            "resting_hr": int(rng.gauss(62, 4)),
            "steps": int(max(rng.gauss(8200, 2600), 800)),
        })
    return rows


def build_workouts(rng: random.Random) -> list[dict]:
    """每周 2~4 次运动，周末概率更高。"""
    rows: list[dict] = []
    start = ANCHOR - timedelta(days=DAYS - 1)
    names = list(WORKOUT_TYPES)
    for i in range(DAYS):
        d = start + timedelta(days=i)
        # 工作日 32% 概率，周末 55% 概率
        p = 0.55 if d.weekday() >= 5 else 0.32
        if rng.random() > p:
            continue
        kind = rng.choice(names)
        lo, hi = WORKOUT_TYPES[kind]
        duration = rng.choice([20, 30, 40, 45, 50, 60, 75, 90])
        kcal = int(duration * rng.uniform(lo, hi))
        rows.append({
            "date": d.isoformat(),
            "type": kind,
            "duration_min": duration,
            "kcal": kcal,
            "avg_hr": int(rng.gauss(132 if kind != "瑜伽" else 98, 9)),
        })
    return rows


def main() -> None:
    rng = random.Random(SEED)                 # 固定种子：每次生成完全一致
    payload = {
        "data_as_of": ANCHOR.isoformat(),      # 数据截止日：工具用它判断「未来日期」
        "generator": "data/generate_data.py",
        "seed": SEED,
        "profile": {
            "name": "本人",
            "height_cm": 175.0,
            "birth_year": 1996,
            "sex": "male",
            "device": "手环（家庭版）",
        },
        "daily": build_daily(rng),
        "workouts": build_workouts(rng),
        "foods": [
            {"name": n, "kcal_per_100g": k, "portion": p} for n, k, p in FOODS
        ],
    }
    out = Path(__file__).with_name("records.json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {out}")
    print(f"  日记录 {len(payload['daily'])} 条 / 运动 {len(payload['workouts'])} 条 / 食物 {len(payload['foods'])} 种")


if __name__ == "__main__":
    main()
