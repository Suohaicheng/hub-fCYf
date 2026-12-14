"""CLI 模式的「工具本体」：一条命令 = 一次工具调用。

它可以完全脱离 Agent 单独使用：
    python fitagent/toolcli.py daily --date 2026-12-09
    python fitagent/toolcli.py gap --intake 1800 --burn 2300

这也是 CLI 接法的隐藏好处：调试点友好 —— 把模型写的那条命令粘到终端里，
看到的就是 Agent 看到的东西。

安全边界（三道闸门）：
  1. 白名单：只有下面 6 个子命令能执行，其余一律拒绝，且不进子进程；
  2. 不走 shell：argv 用参数列表直接交给 subprocess，shell=False，
     管道、重定向、$(...) 都没有机会被解释；
  3. 超时：单次命令 45 秒，挡住「模型拼出一条会卡死的命令」。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许 `python fitagent/toolcli.py ...` 直接跑（不依赖包已安装）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fitagent import tools  # noqa: E402

SUBCOMMANDS = {
    # 子命令 → (标准工具名, 参数映射)
    "daily": ("get_daily_record", {"date": "date"}),
    "range": ("list_daily_records", {"start": "start_date", "end": "end_date",
                                     "limit": "limit"}),
    "workout": ("list_workouts", {"start": "start_date", "end": "end_date",
                                  "limit": "limit"}),
    "stats": ("calc_stats", {"start": "start_date", "end": "end_date",
                             "metric": "metric", "op": "operation"}),
    "bmi": ("calc_bmi", {"height": "height_cm", "weight": "weight_kg"}),
    "gap": ("calc_energy_gap", {"intake": "intake_kcal", "burn": "burn_kcal"}),
    "food": ("search_food_calorie", {"keyword": "keyword", "limit": "limit"}),
}

ALLOWED = set(SUBCOMMANDS)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="toolcli", description="FitAgent 命令行工具集")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("daily", help="查某一天的体征快照")
    d.add_argument("--date", required=True, help="YYYY-MM-DD")

    r = sub.add_parser("range", help="查一段时间的体征记录")
    r.add_argument("--start", required=True)
    r.add_argument("--end", required=True)
    r.add_argument("--limit", type=int, default=None)

    w = sub.add_parser("workout", help="查一段时间的运动记录")
    w.add_argument("--start", required=True)
    w.add_argument("--end", required=True)
    w.add_argument("--limit", type=int, default=None)

    st = sub.add_parser("stats", help="区间统计（平均/合计/最大/最小/变化量）")
    st.add_argument("--start", required=True)
    st.add_argument("--end", required=True)
    st.add_argument("--metric", default="weight_kg")
    st.add_argument("--op", default="mean")

    b = sub.add_parser("bmi", help="计算 BMI")
    b.add_argument("--height", type=float, required=True)
    b.add_argument("--weight", type=float, required=True)

    g = sub.add_parser("gap", help="算热量缺口")
    g.add_argument("--intake", type=float, required=True)
    g.add_argument("--burn", type=float, required=True)

    f = sub.add_parser("food", help="查食物热量")
    f.add_argument("--keyword", required=True)
    f.add_argument("--limit", type=int, default=None)
    return p


def run_argv(argv: list[str]) -> dict:
    """把一条命令行翻译成一次工具调用。参数名映射就在这里（--from/--to 那一类坑）。"""
    if not argv:
        return {"ok": False, "error_type": "param_error", "latency_ms": 0,
                "content": "【参数错误】没有给出子命令。可用的子命令："
                           + "、".join(sorted(ALLOWED)) + "。下一步：用 `<子命令> --参数` 的写法重试。"}

    cmd = argv[0]
    if cmd not in ALLOWED:
        return {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                "content": f"【命令被拒绝】`{cmd}` 不在白名单内。"
                           f"可用子命令：{'、'.join(sorted(ALLOWED))}。"
                           f"下一步：只用白名单内的子命令，不支持管道、重定向与其他 shell 语法。"}

    tool_name, mapping = SUBCOMMANDS[cmd]
    parser = _build_parser()
    try:
        ns = parser.parse_args(argv)          # 参数错会在这里被 argparse 拦下
    except SystemExit:
        return {"ok": False, "error_type": "param_error", "latency_ms": 0,
                "content": f"【参数错误】`{cmd}` 的参数不合法。请按工具说明重写这条命令"
                           f"（子命令后跟 `--参数名 值`）。"}

    raw = vars(ns)
    args = {mapping[k]: v for k, v in raw.items()
            if k in mapping and v is not None and k != "cmd"}
    return tools.dispatch(tool_name, args)


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    result = run_argv(sys.argv[1:])
    # stdout 只输出这一份 JSON：CLI 接法靠它把结构化结果带回父进程
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
