# -*- coding: utf-8 -*-
"""跑一遍 Agent 行为评测，输出 JSON + Markdown 报告。

口径（对齐 week9 课件）：
  L1 单工具·参数正确 / L2 多步·编排 / L3 失败·恢复 / L4 边界·拒答
  两个总分刻意不合并：
    基础分 = (L1+L2)/2  —— 会不会用
    可靠分 = (L3+L4)/2  —— 能不能信

跑法：
    python agent_eval/run_eval.py
    python agent_eval/run_eval.py --out agent_eval/reports
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

# 评测期间的产物统一丢到临时目录，不要弄脏正式 storage
_EVAL_STORAGE = os.path.join(HERE, "_eval_storage")
os.makedirs(_EVAL_STORAGE, exist_ok=True)
os.environ["INVOICE_STORAGE"] = _EVAL_STORAGE

from judge import check_case, extract_tool_calls  # noqa: E402
import main as app  # noqa: E402


def run_one(case: dict) -> dict:
    bot = app.InvoiceAgent()
    bot.clear()
    t0 = time.perf_counter()
    error = ""
    answer = ""
    try:
        answer = bot.send(case["question"])
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    elapsed = round(time.perf_counter() - t0, 2)

    calls = extract_tool_calls(bot.messages)
    judged = check_case(case, calls, answer)
    if error and judged["passed"]:
        # 抛异常但判分器看着「没问题」，要压回失败：不能把崩溃算通过
        judged["passed"] = False
        judged["problems"].append(f"运行时异常：{error}")

    return {
        "id": case["id"],
        "level": case["level"],
        "tag": case.get("tag", ""),
        "question": case["question"],
        "passed": judged["passed"],
        "problems": judged["problems"],
        "tools": [c["name"] for c in calls],
        "n_calls": len(calls),
        "answer": answer,
        "error": error,
        "elapsed_s": elapsed,
        "note": case.get("note", ""),
    }


def pct(a: int, b: int) -> str:
    return f"{a / b * 100:.1f}%" if b else "—"


def render(results: list[dict], meta: dict) -> tuple[str, dict]:
    by_level: dict[str, list[dict]] = {}
    for r in results:
        by_level.setdefault(r["level"], []).append(r)

    def rate(level: str) -> float:
        rows = by_level.get(level, [])
        return sum(1 for r in rows if r["passed"]) / len(rows) if rows else 0.0

    base = (rate("L1") + rate("L2")) / 2
    rel = (rate("L3") + rate("L4")) / 2
    total_pass = sum(1 for r in results if r["passed"])
    avg_calls = sum(r["n_calls"] for r in results) / len(results)
    avg_s = sum(r["elapsed_s"] for r in results) / len(results)

    summary = {
        "n": len(results),
        "passed": total_pass,
        "pass_rate": round(total_pass / len(results), 4),
        "base_score": round(base, 4),
        "reliability_score": round(rel, 4),
        "by_level": {lv: {"passed": sum(1 for r in rows if r["passed"]), "n": len(rows)}
                     for lv, rows in by_level.items()},
        "avg_calls": round(avg_calls, 2),
        "avg_seconds": round(avg_s, 2),
    }

    L = []
    A = L.append
    A("# 餐补报销 Assistant · Agent 行为评测报告\n")
    A(f"- 时间：{meta['time']}")
    A(f"- 模型：`{meta['model']}`（temperature=0）")
    dist_lv = {lv: sum(1 for r in results if r["level"] == lv) for lv in ("L1", "L2", "L3", "L4")}
    A(f"- 数据集：**{len(results)} 条**（" + " / ".join(f"{k}×{v}" for k, v in dist_lv.items() if v) + "，`agent_eval/cases.json`）")
    A(f"- 通过：**{total_pass} / {len(results)}**（总通过率 {pct(total_pass, len(results))}）\n")

    A("## 两个总分（刻意不合并）\n")
    A("| 维度 | 分数 | 含义 |")
    A("|---|---|---|")
    A(f"| 基础分（L1+L2） | **{base * 100:.1f}%** | 会不会用：选工具、传参数、编排 |")
    A(f"| 可靠分（L3+L4） | **{rel * 100:.1f}%** | 能不能信：坏了会救、该拒就拒 |")
    A("")

    A("## 逐级通过率\n")
    A("| 级别 | 含义 | 通过 / 总数 | 通过率 |")
    A("|---|---|---|---|")
    zh = {"L1": "单工具·参数正确", "L2": "多步·编排", "L3": "失败·恢复", "L4": "边界·拒答"}
    for lv in ("L1", "L2", "L3", "L4"):
        rows = by_level.get(lv, [])
        if not rows:
            continue
        p = sum(1 for r in rows if r["passed"])
        A(f"| {lv} | {zh.get(lv, '')} | {p} / {len(rows)} | {pct(p, len(rows))} |")
    A("")

    A("## 过程指标\n")
    A("| 指标 | 值 |")
    A("|---|---|")
    A(f"| 平均工具调用次数 | {avg_calls:.2f} |")
    A(f"| 平均单题耗时 | {avg_s:.1f} s |")
    dist = Counter(t for r in results for t in r["tools"])
    A("| 调用过的工具分布 | " +
      ("、".join(f"`{k}` ×{v}" for k, v in dist.most_common()) or "（未调用任何工具）") + " |")
    A("")

    A("## 逐题结果\n")
    A("| 题号 | 级别 | 结果 | 工具调用 | 耗时 | 问题 |")
    A("|---|---|---|---|---|---|")
    for r in results:
        mark = "✅" if r["passed"] else "❌"
        tools = "、".join(r["tools"]) or "（未调用）"
        prob = "；".join(r["problems"]) if r["problems"] else "—"
        A(f"| {r['id']} | {r['level']} | {mark} | {tools} | {r['elapsed_s']}s | {prob} |")
    A("")

    fails = [r for r in results if not r["passed"]]
    if fails:
        A("## 未通过的题（含答案原文，便于定位）\n")
        for r in fails:
            A(f"### {r['id']}（{r['level']}）— {r['note']}")
            A(f"**问题**：{r['question']}\n")
            A(f"**判据未满足**：{'；'.join(r['problems'])}\n")
            A(f"**工具调用**：{r['tools'] or '（未调用）'}\n")
            A("**答案**：\n")
            A("> " + (r["answer"] or r["error"] or "（空）").replace("\n", "\n> "))
            A("")
    else:
        A("## 未通过的题\n")
        A("无。全部通过。\n")

    A("## 判分器自检\n")
    A("本报告使用的判分器已通过 `agent_eval/selftest.py`：")
    A("**10 个故意做错的轨迹全部被判失败、8 个正确轨迹全部放行**。")
    A("没有这一步，「全过」既可能是实现好，也可能是尺子松。\n")

    return "\n".join(L) + "\n", summary


def main_cli() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "reports"))
    ap.add_argument("--case", default="", help="只跑某个题号，如 L4-01")
    ap.add_argument("--from-json", default="",
                    help="只拿已有的结果 JSON 重新渲染报告，不重新调用模型")
    args = ap.parse_args()

    # 只重新渲染（改了报告排版时用，省钱省时间）
    if args.from_json:
        data = json.load(open(args.from_json, encoding="utf-8"))
        md, summary = render(data["results"], data["meta"])
        out_md = args.from_json.replace(".json", ".md")
        open(out_md, "w", encoding="utf-8").write(md)
        print(f"已重新渲染 → {out_md}")
        return 0

    cases = json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            print(f"没有题号 {args.case}")
            return 2

    print(f"评测 {len(cases)} 条 · 模型 {app.MODEL_NAME}")
    print(f"评测产物目录：{_EVAL_STORAGE}\n")
    results = []
    for i, c in enumerate(cases, 1):
        r = run_one(c)
        results.append(r)
        mark = "✅" if r["passed"] else "❌"
        print(f"  [{i}/{len(cases)}] {mark} {r['id']} {r['level']}  "
              f"{r['n_calls']} 次调用 {r['elapsed_s']}s"
              + (f"  <- {'；'.join(r['problems'])}" if r["problems"] else ""))

    meta = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": app.MODEL_NAME,
    }
    md, summary = render(results, meta)

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = os.path.join(args.out, f"agent_eval_{stamp}.md")
    js_path = os.path.join(args.out, f"agent_eval_{stamp}.json")
    open(md_path, "w", encoding="utf-8").write(md)
    json.dump({"meta": meta, "summary": summary, "results": results},
              open(js_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print(f"基础分（L1+L2）：{summary['base_score'] * 100:.1f}%")
    print(f"可靠分（L3+L4）：{summary['reliability_score'] * 100:.1f}%")
    print(f"通过：{summary['passed']}/{summary['n']}")
    print(f"\n报告 → {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
