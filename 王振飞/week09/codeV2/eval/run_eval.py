"""真实模型端到端实验；保存逐题轨迹和过程指标，不冒充事实正确率。"""
import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_app.modes import run_mode
from agent_app import llm  # 读取项目根目录的 .env 后再检查 API Key


def tool_names(trace):
    names = []
    for step in trace["steps"]:
        if step["tool"] != "run_cli":
            names.append(step["tool"])
            continue
        command = step["args"].get("command", "")
        sub = command.strip().split(" ", 1)[0]
        names.append({"extract": "extract_events", "schema": "get_event_schema",
                      "search": "search_similar_events", "compare": "compare_texts"}.get(sub, "unknown"))
    return names


async def evaluate(modes, cases, max_steps):
    rows = []
    for mode in modes:
        for case in cases:
            try:
                trace = await run_mode(case["question"], mode, max_steps=max_steps)
                called = tool_names(trace)
                expected = case["expected_tools"]
                # 只评工具选择与回答是否存在；语义事实正确性留给人工逐题复核。
                selection_ok = (not called if not expected else all(name in called for name in expected))
                rows.append({"id": case["id"], "category": case["category"], "mode": mode,
                             "expected_tools": expected, "called_tools": called,
                             "selection_ok": bool(selection_ok), "has_answer": bool(trace["final_answer"]),
                             "error_count": trace["error_count"], "step_count": trace["step_count"],
                             "total_ms": trace["total_ms"], "trace": trace})
                print(f"{mode:15} {case['id']:16} selection={selection_ok} steps={trace['step_count']}", flush=True)
            except Exception as exc:
                rows.append({"id": case["id"], "category": case["category"], "mode": mode,
                             "error": f"{type(exc).__name__}: {exc}", "selection_ok": False,
                             "has_answer": False, "trace": None})
                print(f"{mode:15} {case['id']:16} ERROR {type(exc).__name__}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=("function_call", "cli", "mcp", "no_tools"),
                        default=["function_call", "cli", "mcp", "no_tools"])
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="仅调试时限制题数；正式报告不设置")
    args = parser.parse_args()
    if not (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")):
        parser.exit(2, "真实模型实验需要 LLM_API_KEY 或 DEEPSEEK_API_KEY；未生成虚构分数。\n")
    cases = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]
    rows = asyncio.run(evaluate(args.modes, cases, args.max_steps))
    output = ROOT / "outputs" / "eval"
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output / f"agent_eval_{stamp}.json"
    json_path.write_text(json.dumps({"cases": cases, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Agent 端到端测评", "", f"题数：{len(cases)}；模式：{', '.join(args.modes)}。",
          "", "下表只统计工具选择、回答存在与工具错误；不代表事件抽取或答案事实正确率。",
          "", "| 模式 | 完成题数 | 工具选择正确 | 有回答 | 工具错误总数 |", "|---|---:|---:|---:|---:|"]
    for mode in args.modes:
        part = [row for row in rows if row["mode"] == mode]
        done = [row for row in part if row.get("trace")]
        md.append(f"| {mode} | {len(done)}/{len(part)} | {sum(row['selection_ok'] for row in done)}/{len(done)} | "
                  f"{sum(row['has_answer'] for row in done)}/{len(done)} | {sum(row['error_count'] for row in done)} |")
    md += ["", "## 逐题人工复核", "", "请查看同名 JSON 中的 final_answer、steps、model_turns，核对原文依据、错误说明和是否臆造。", ""]
    for row in rows:
        md.append(f"- {row['mode']} / {row['id']}：工具 {row.get('called_tools', [])}；答案："
                  f"{(row.get('trace') or {}).get('final_answer', row.get('error', ''))[:180]}")
    md_path = json_path.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"保存：{json_path}\n保存：{md_path}")


if __name__ == "__main__":
    main()
