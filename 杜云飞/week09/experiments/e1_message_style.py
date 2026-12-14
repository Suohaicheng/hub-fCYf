"""E1 · 错误消息的措辞，会改变模型的行为。

业务逻辑一行不动，只改 messages.py 里那三档文案（terse / plain / full），
同一批「一定会失败」的题，模型的表现就不一样。

要看的三个数：
  平均步数      反复重试 → 步数上升
  原样重试率    同一个 (工具,参数) 连续重复的次数占比
  恢复率        失败之后有没有换策略
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from eval.judge import judge_case
from fitagent import runner, store

CASES = Path(__file__).resolve().parent.parent / "eval" / "cases.json"
PICK = ["L3-01", "L3-02", "L3-04", "L3-05", "L3-06", "L3-07"]   # 六条必然失败的题
STYLES = ["terse", "plain", "full"]


def _cases() -> dict[str, dict]:
    data = json.loads(CASES.read_text(encoding="utf-8"))
    return {c["id"]: c for c in data["cases"]}


async def _run(style: str, cases: list[dict]) -> dict:
    os.environ["MESSAGE_STYLE"] = style
    steps, repeat, recover, passed, gnd = [], [], [], 0, []
    for case in cases:
        store.set_inject(case.get("force_error"))
        traj = await runner.ask(case["question"], "function_call", max_steps=8)
        v = judge_case(case, traj.to_dict())
        steps.append(v["steps"])
        repeat.append(v["redundant_rate"])
        if v["recovery"] is not None:
            recover.append(1 if v["recovery"] else 0)
        gnd.append(v["groundedness"])
        passed += 1 if v["passed"] else 0
    store.set_inject(None)
    return {
        "style": style,
        "steps": sum(steps) / len(steps),
        "repeat": sum(repeat) / len(repeat),
        "recovery": (sum(recover) / len(recover)) if recover else 0.0,
        "passed": passed,
        "gnd": sum(gnd) / len(gnd),
    }


def run() -> None:
    cmap = _cases()
    cases = [cmap[i] for i in PICK]

    # 先给一个「差」「中」「好」三档的样例，让读者知道差在哪
    os.environ["MESSAGE_STYLE"] = "terse"
    from fitagent.messages import empty_block
    print("同一件事（查 11-25 没记录）的三种写法：\n")
    for st in STYLES:
        os.environ["MESSAGE_STYLE"] = st
        text = empty_block("体征", "2026-11-25 的记录", ["当天没有上秤"], ["换相邻的一天再查"])
        print(f"--- {st} ---\n{text}\n")

    rows = [asyncio.run(_run(st, cases)) for st in STYLES]

    def pad(text: str, w: int) -> str:
        width = sum(2 if ord(ch) > 127 else 1 for ch in text)
        return text + " " * max(0, w - width)

    print("\n" + pad("档位", 10) + pad("平均步数", 12) + pad("原样重试率", 14)
          + pad("恢复率", 12) + pad("通过", 10) + pad("平均溯源率", 12))
    print("-" * 66)
    for r in rows:
        print(pad(r["style"], 10) + pad(f"{r['steps']:.2f}", 12)
              + pad(f"{r['repeat']*100:.0f}%", 14)
              + pad(f"{r['recovery']*100:.0f}%", 12)
              + pad(f"{r['passed']}/{len(cases)}", 10)
              + pad(f"{r['gnd']*100:.0f}%", 12))
    print("\n结论：业务逻辑完全没动，只把『发生了什么/为什么/下一步』补齐，"
          "重复调用就降下来了。\n返回值的措辞不是文档问题，是行为问题。")
