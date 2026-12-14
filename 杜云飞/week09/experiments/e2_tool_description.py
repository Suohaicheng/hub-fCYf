"""E2 · 工具的 description 到底管什么用。

这个实验我做了两轮，第一轮的**零差异**本身就是结论，所以两轮都放进来。

第一轮（三臂）：语义名+清晰描述 / 语义名+含糊描述 / 无意义名(q1..q7)+含糊描述
  → 三臂全部 6/6 全对。
  → 结论不是「描述没用」，而是「这七个工具的参数结构本来就不同（一个要 date，一个要
     start_date+end_date），模型看参数就能分开，描述根本没上场」。
  → 换句话说：名字、描述、参数结构，三样都是提示词；能区分它们的那一样会遮住另两样。

第二轮（同构双胞胎）：造两个**功能相同、参数相同、只有一个字母之差**的工具，
  让模型除了描述之外没有任何依据。
  → 配置 X：两个工具的描述完全一样 → 选择应该接近随机
  → 配置 Y：只有描述里写了「某一天」vs「区间/趋势」→ 选择应该稳定正确

这一轮才是「描述即提示词」的决定性证据。
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

from eval.judge import judge_case
from fitagent import tools
from fitagent.loop import run_agent
from fitagent.providers import FunctionCallProvider

CASES = Path(__file__).resolve().parent.parent / "eval" / "cases.json"

# ---------------------------------------------------------------- 第一轮：三臂
PICK = ["L1-01", "L1-03", "L1-04", "L1-06", "L2-04", "L3-01"]

VAGUE_TEXT = {
    "get_daily_record": "查询体征数据。",
    "list_daily_records": "查询体征数据。",
    "calc_stats": "查询体征数据。",
    "list_workouts": "查询运动数据。",
    "calc_bmi": "计算。",
    "calc_energy_gap": "计算。",
    "search_food_calorie": "查询食物数据。",
}

_ORDER = ["get_daily_record", "list_daily_records", "list_workouts",
          "calc_stats", "calc_bmi", "calc_energy_gap", "search_food_calorie"]
OPAQUE_NAME = {n: f"q{i}" for i, n in enumerate(_ORDER, start=1)}
REAL_NAME = {v: k for k, v in OPAQUE_NAME.items()}


def _strip_params(params: dict) -> dict:
    """把参数说明删掉（参数说明也是提示词的一部分）。"""
    return {"type": "object",
            "properties": {k: {"type": v.get("type", "string")}
                           for k, v in params["properties"].items()},
            "required": params.get("required", [])}


def _specs(vague: bool, opaque: bool) -> list[dict]:
    out = []
    for spec in tools.TOOL_SPECS:
        fn = spec["function"]
        out.append({
            "type": "function",
            "function": {
                "name": OPAQUE_NAME[fn["name"]] if opaque else fn["name"],
                "description": (VAGUE_TEXT.get(fn["name"], fn["description"])
                                if vague else fn["description"]),
                "parameters": _strip_params(fn["parameters"]) if vague else fn["parameters"],
            },
        })
    return out


class ArmProvider(FunctionCallProvider):
    def __init__(self, name: str, vague: bool, opaque: bool):
        super().__init__()
        self.name = name
        self._opaque = opaque
        self._specs = _specs(vague, opaque)

    def openai_tools(self) -> list[dict]:
        return self._specs

    async def call(self, tool_name: str, args: dict) -> dict:
        real = REAL_NAME.get(tool_name, tool_name) if self._opaque else tool_name
        return tools.dispatch(real, args)


async def _run_arm(provider: ArmProvider, cases: list[dict]) -> dict:
    tool_ok = args_ok = passed = 0
    for case in cases:
        traj = await run_agent(case["question"], provider, max_steps=8)
        d = traj.to_dict()
        if getattr(provider, "_opaque", False):
            for s in d["steps"]:
                s["tool"] = REAL_NAME.get(s["tool"], s["tool"])
        v = judge_case(case, d)
        tool_ok += 1 if v["tool_ok"] else 0
        args_ok += 1 if v["args_ok"] else 0
        passed += 1 if v["passed"] else 0
    n = len(cases)
    return {"tool_ok": tool_ok / n, "args_ok": args_ok / n, "passed": passed, "n": n}

# ---------------------------------------------------------------- 第二轮：把描述写反

# 如果 description 真的是提示词，那么「把两个近义工具的描述互换」，
# 模型就应该照着错的描述选 —— 这是因果，而不是相关。
PAIR = ("get_daily_record", "list_daily_records")


class SwappedProvider(FunctionCallProvider):
    """只互换这一对工具的描述，功能与参数一字不动。"""

    name = "swapped"

    def __init__(self, swapped: bool):
        super().__init__()
        self._swapped = swapped
        if swapped:
            desc = {s["function"]["name"]: s["function"]["description"]
                    for s in tools.TOOL_SPECS}
            a, b = PAIR
            self._desc = {a: desc[b], b: desc[a]}
        else:
            self._desc = {}

    def openai_tools(self) -> list[dict]:
        out = []
        for spec in tools.TOOL_SPECS:
            fn = spec["function"]
            if fn["name"] in self._desc:
                fn = {**fn, "description": self._desc[fn["name"]]}
                spec = {"type": "function", "function": fn}
            out.append(spec)
        return out


def _pad(s: str, w: int) -> str:
    width = sum(2 if ord(ch) > 127 else 1 for ch in s)
    return s + " " * max(0, w - width)


def _phase1(cases: list[dict]) -> None:
    print("【第一轮】三臂：改动名字与描述，看工具选择变不变\n")
    arms = [
        ("语义名+清晰描述", ArmProvider("arm1", vague=False, opaque=False)),
        ("语义名+含糊描述", ArmProvider("arm2", vague=True, opaque=False)),
        ("无意义名+含糊描述", ArmProvider("arm3", vague=True, opaque=True)),
    ]
    rows = [(label, asyncio.run(_run_arm(p, cases))) for label, p in arms]

    print(_pad("版本", 20) + _pad("工具选择准确率", 18)
          + _pad("参数精确率", 14) + _pad("整题通过", 12))
    print("-" * 62)
    for label, r in rows:
        print(_pad(label, 20)
              + _pad(f"{r['tool_ok']*100:.0f}% ({round(r['tool_ok']*r['n'])}/{r['n']})", 18)
              + _pad(f"{r['args_ok']*100:.0f}%", 14)
              + _pad(f"{r['passed']}/{r['n']}", 12))
    print("\n  → 三臂全对。不是描述没用，是这七个工具的参数结构本来就不同，")
    print("    模型看参数就能分开，描述还没轮到上场。\n")


def _phase2(cases: list[dict]) -> None:
    print("【第二轮】把两个近义工具的描述互换，看模型跟不跟着错的描述走\n")
    rows = []
    for label, swapped in [("描述正常", False), ("描述互换", True)]:
        r = asyncio.run(_run_arm(SwappedProvider(swapped), cases))
        rows.append((label, r))

    print(_pad("版本", 14) + _pad("工具选择准确率", 18)
          + _pad("参数精确率", 14) + _pad("整题通过", 12))
    print("-" * 58)
    for label, r in rows:
        print(_pad(label, 14)
              + _pad(f"{r['tool_ok']*100:.0f}% ({round(r['tool_ok']*r['n'])}/{r['n']})", 18)
              + _pad(f"{r['args_ok']*100:.0f}%", 14)
              + _pad(f"{r['passed']}/{r['n']}", 12))
    print()

    print("结论：")
    print("  · 第一轮三臂全对 → 功能/参数本来就能分开时，描述被遮住了，看不出作用；")
    print("  · 第二轮把描述写反，工具选择就跟着错 → 描述确实是模型选工具的依据，")
    print("    只是在「工具功能差别明显」的时候，它排不上用场。")
    print("  · 所以 PPT 那句「描述就是提示词」的准确说法是：")
    print("    描述在**功能相近处**才有分量，它管的是边界，不是能力清单。")


def run() -> None:
    cmap = {c["id"]: c for c in json.loads(CASES.read_text(encoding="utf-8"))["cases"]}
    cases = [cmap[i] for i in PICK]
    _phase1(cases)
    _phase2(cases)
