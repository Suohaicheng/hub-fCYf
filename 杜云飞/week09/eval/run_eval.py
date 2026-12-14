"""跑评测集，出双轨基线。

用法：
    python cli.py eval --modes function_call,no_tools
    python cli.py eval --modes cli --limit 8      # 只跑前 8 条
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.judge import judge_case, summarize          # noqa: E402
from fitagent import config, runner, store            # noqa: E402

CASES = Path(__file__).with_name("cases.json")


def load_cases(limit: int = 0) -> list[dict]:
    data = json.loads(CASES.read_text(encoding="utf-8"))
    cases = data["cases"]
    return cases[:limit] if limit else cases


async def run_mode(mode: str, cases: list[dict], q_emit=None) -> dict:
    results = []
    for i, case in enumerate(cases, 1):
        store.set_inject(case.get("force_error"))      # 每个用例前设置失败注入
        t0 = time.perf_counter()
        traj = await runner.ask(case["question"], mode, max_steps=8)
        dt = int((time.perf_counter() - t0) * 1000)
        verdict = judge_case(case, traj.to_dict())
        verdict["wall_ms"] = dt
        results.append(verdict)

        flag = "PASS" if verdict["passed"] else "FAIL"
        fails = [k for k in ("tool_ok", "args_ok", "steps_ok", "contains_ok",
                             "refuse_ok") if not verdict[k]]
        if verdict["groundedness"] < float(case.get("groundedness_min", 0.8)):
            fails.append(f"gnd={verdict['groundedness']}")
        print(f"  [{i:02d}/{len(cases)}] {case['id']:6s} {flag:4s} "
              f"{verdict['steps']}步 {dt:5d}ms "
              f"{'' if verdict['passed'] else '失败项: ' + ','.join(fails)}")
    store.set_inject(None)
    return {"mode": mode, "summary": summarize(results), "results": results}


def _md(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# 评测报告 · {report['mode']}",
        "",
        f"- 用例数：{s['n']}　通过：{s['passed']}（{s['pass_rate']*100:.1f}%）",
        f"- **基础分（L1+L2）**：{s['基础分']}　**可靠分（L3+L4）**：{s['可靠分']}",
        f"- 逐级通过率：L1 {s['L1']*100:.0f}% / L2 {s['L2']*100:.0f}% / "
        f"L3 {s['L3']*100:.0f}% / L4 {s['L4']*100:.0f}%",
        f"- 溯源率：{s['溯源率']*100:.1f}%　编造题数：{s['编造题数']}",
        f"- 工具选择准确率：{s['工具选择准确率']*100:.0f}%　参数精确率：{s['参数精确率']*100:.0f}%",
        f"- 平均步数：{s['平均步数']}　冗余调用率：{s['冗余调用率']*100:.1f}%",
        "",
        "| 用例 | 级 | 结果 | 步数 | 工具 | 参数 | 要点 | 拒答 | 溯源 | 编造数字 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        mark = "✅" if r["passed"] else "❌"
        fab = "、".join(r["fabricated"][:3]) or ""
        lines.append(
            f"| {r['id']} | {r['level']} | {mark} | {r['steps']} | "
            f"{'✓' if r['tool_ok'] else '✗'} | {'✓' if r['args_ok'] else '✗'} | "
            f"{'✓' if r['contains_ok'] else '✗'} | {'✓' if r['refuse_ok'] else '✗'} | "
            f"{r['groundedness']*100:.0f}% | {fab} |")
    return "\n".join(lines)


async def _main(modes: list[str], limit: int) -> None:
    cases = load_cases(limit)
    ts = time.strftime("%Y%m%d_%H%M%S")
    for mode in modes:
        print(f"\n=== 模式 {mode} · {len(cases)} 条 ===")
        report = await run_mode(mode, cases)
        s = report["summary"]
        print(f"  → 基础分 {s['基础分']} / 可靠分 {s['可靠分']} / "
              f"溯源率 {s['溯源率']*100:.1f}% / 通过 {s['passed']}/{s['n']}")
        out = config.OUTPUT_DIR / f"eval_{mode}_{ts}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        out.with_suffix(".md").write_text(_md(report), encoding="utf-8")
        print(f"  [保存] {out}")


def main(modes: str = "function_call", limit: int = 0, tag: str = "run") -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    asyncio.run(_main([m.strip() for m in modes.split(",") if m.strip()], limit))


if __name__ == "__main__":
    main()
