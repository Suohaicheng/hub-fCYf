"""五个对照实验的统一入口。

    python cli.py exp e1     # 只跑某一个
    python cli.py exp all    # 全跑
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def run_all(which: str = "all") -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    table = {
        "e1": ("E1 · 错误消息措辞三档", "experiments.e1_message_style"),
        "e2": ("E2 · 工具描述含糊 vs 清晰", "experiments.e2_tool_description"),
        "e3": ("E3 · 上下文预算与截断", "experiments.e3_context_budget"),
        "e4": ("E4 · 三个坑现场复现", "experiments.e4_pitfalls"),
        "e5": ("E5 · 三种接法同题对比", "experiments.e5_three_modes"),
    }
    todo = list(table) if which == "all" else [which]

    import importlib
    for key in todo:
        title, mod = table[key]
        print("\n" + "=" * 78)
        print(f"### {title}")
        print("=" * 78)
        importlib.import_module(mod).run()
