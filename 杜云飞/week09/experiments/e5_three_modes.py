"""E5 · 三种接法，同一条循环。

同一道题、同一个模型、同一份工具实现，只换 Provider：
  轨迹格式一模一样 → 前端与评测只写一遍
  分数接近          → 能力上限由模型和工具决定，不由接法决定
  单次调用耗时差一个量级 → 这正是「接法是薄壳」要付的那层壳的钱
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time

from eval.judge import judge_case
from fitagent import providers, runner, tools
from fitagent.providers import CliProvider, FunctionCallProvider

QUESTION = "我今天体重多少？和11月1日比轻了多少？"
CASES_PATH = None


def _case() -> dict:
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "eval" / "cases.json"
    cmap = {c["id"]: c for c in json.loads(p.read_text(encoding="utf-8"))["cases"]}
    # 用 L2-02 作为判分依据（同样是「今天 vs 11月1日」）
    return cmap["L2-02"]


async def _overhead(mode: str, n: int = 5) -> float:
    """纯调用开销：不经过模型，直接量一次工具调用的中位耗时（毫秒）。"""
    samples = []

    def _one(provider):
        t0 = time.perf_counter()
        return provider

    if mode == "function_call":
        p = FunctionCallProvider()
        for _ in range(n):
            t0 = time.perf_counter()
            await p.call("get_daily_record", {"date": "2026-12-09"})
            samples.append((time.perf_counter() - t0) * 1000)
    elif mode == "cli":
        p = CliProvider()
        for _ in range(n):
            t0 = time.perf_counter()
            await p.call("run_cli", {"command": "daily --date 2026-12-09"})
            samples.append((time.perf_counter() - t0) * 1000)
    else:
        async with providers.mcp_session() as (session, schema):
            p = providers.McpProvider(session, schema)
            for _ in range(n):
                t0 = time.perf_counter()
                await p.call("get_daily_record", {"date": "2026-12-09"})
                samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


async def _run_all() -> None:
    case = _case()
    rows = []
    for mode in ("function_call", "cli", "mcp"):
        traj = await runner.ask(QUESTION, mode, max_steps=6)
        v = judge_case(case, traj.to_dict())
        rows.append({
            "mode": mode,
            "steps": len(traj.steps),
            "tool_calls": " → ".join(traj.tool_names) or "（无）",
            "ms": traj.total_ms,
            "tokens": traj.total_tokens.get("prompt", 0) + traj.total_tokens.get("completion", 0),
            "passed": v["passed"],
            "answer": traj.final_answer.replace("\n", " ")[:70],
        })

    print(f"{'接法':<14}{'步数':<6}{'耗时':<9}{'tokens':<9}{'判分':<6}轨迹")
    print("-" * 92)
    for r in rows:
        print(f"{r['mode']:<14}{r['steps']:<6}{r['ms']:<9}{r['tokens']:<9}"
              f"{'PASS' if r['passed'] else 'FAIL':<6}{r['tool_calls']}")

    print("\n单次工具调用的纯开销（不含模型，5 次取中位）：")
    for mode in ("function_call", "cli", "mcp"):
        ms = await _overhead(mode)
        print(f"  {mode:<14}{ms:8.1f} ms")

    print("\n结论：轨迹结构一模一样、分数落在同一档，差别只在「这层壳要付多少钱」。")
    print("      FC 最快最稳；CLI 生态最强但每次多一层进程启动；MCP 加工具的成本恒定。")


def run() -> None:
    asyncio.run(_run_all())
