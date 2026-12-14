#!/usr/bin/env python3
"""小型评测：固定题目，检查「是否调对了工具」+「最终回答是否包含关键结果」。

说明：离线模式的规划器是规则实现，用它跑评测只能验证 harness、工具和评测链路，
不能当成模型能力分数。真实分数请配置 API Key 后运行：

    python eval/run_eval.py --backend llm

评测指标故意拆成两项：
  - 工具序列：模型有没有选对工具、有没有按正确顺序调用；
  - 答案命中：最终回答里有没有出现关键结果（防止“调了工具但答错”）。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toolcall.agent import Agent  # noqa: E402
from toolcall.llm import LLMClient, LLMConfigError  # noqa: E402
from toolcall.models import LLMModel, ScriptedModel  # noqa: E402


@dataclass
class Case:
    question: str
    tools: list[str]
    keywords: list[str]


CASES = [
    Case("(12.5+3)*4 等于多少？", ["calculator"], ["62"]),
    Case("2 的 10 次方加上 sqrt(144) 是多少？", ["calculator"], ["1036"]),
    Case("0.1+0.2 等于多少？", ["calculator"], ["0.3"]),
    Case("现在纽约几点？", ["get_current_time"], ["当前时间"]),
    Case("现在北京时间几点？", ["get_current_time"], ["当前时间"]),
    Case("30 摄氏度等于多少华氏度？", ["unit_convert"], ["86"]),
    Case("5 公里等于多少英里？", ["unit_convert"], ["3.106"]),
    Case("1 GB 等于多少 MB？", ["unit_convert"], ["1024"]),
    Case("5 公里等于多少英里？再乘以 2 是多少？", ["unit_convert", "calculator"], ["6.213"]),
    Case("100 除以 7，保留两位小数。", ["calculator", "calculator"], ["14.29"]),
    Case("1 除以 0 等于多少？", ["calculator"], ["不能"]),
    Case("帮我写一首关于秋天的诗。", [], []),
]


def build_model(backend: str):
    if backend == "offline":
        return ScriptedModel(), "offline-scripted"
    try:
        client = LLMClient.from_env()
        return LLMModel(client), f"{client.model} @ {client.base_url}"
    except LLMConfigError as exc:
        if backend == "llm":
            raise
        print(f"提示：{exc}\n自动使用离线模式（只验证链路，不代表模型能力）。")
        return ScriptedModel(), "offline-scripted"


def evaluate(backend: str, max_steps: int) -> dict:
    model, label = build_model(backend)
    rows = []
    for case in CASES:
        trace = Agent(model, max_steps=max_steps).run(case.question)
        actual_tools = [step.tool for step in trace.steps]
        tool_match = actual_tools == case.tools
        tool_subset = actual_tools[: len(case.tools)] == case.tools
        answer_match = all(keyword in trace.final_answer for keyword in case.keywords)
        ok = tool_match and answer_match
        rows.append({
            "question": case.question,
            "expected_tools": case.tools,
            "actual_tools": actual_tools,
            "tool_match": tool_match,
            "tool_subset": tool_subset,
            "keywords": case.keywords,
            "answer_match": answer_match,
            "success": ok,
            "steps": len(trace.steps),
            "duration_ms": trace.duration_ms,
            "final_answer": trace.final_answer,
            "stopped_reason": trace.stopped_reason,
        })

    total = len(rows)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "backend": label,
        "model": model.name,
        "total": total,
        "success": sum(row["success"] for row in rows),
        "tool_exact": sum(row["tool_match"] for row in rows),
        "tool_subset": sum(row["tool_subset"] for row in rows),
        "answer_hit": sum(row["answer_match"] for row in rows),
        "avg_steps": round(sum(row["steps"] for row in rows) / total, 2),
        "rows": rows,
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# 工具调用评测结果",
        "",
        f"- 时间：{result['generated_at']}",
        f"- 后端：{result['backend']}",
        f"- 用例数：{result['total']}",
        f"- 任务成功率：{result['success']}/{result['total']}",
        f"- 工具序列完全匹配：{result['tool_exact']}/{result['total']}",
        f"- 工具序列前缀匹配：{result['tool_subset']}/{result['total']}",
        f"- 关键结果命中：{result['answer_hit']}/{result['total']}",
        f"- 平均步数：{result['avg_steps']}",
        "",
        "| # | 问题 | 期望工具 | 实际工具 | 工具对 | 答案命中 | 结果 |",
        "|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(result["rows"], start=1):
        question = row["question"].replace("|", "\\|")
        expected = " → ".join(row["expected_tools"]) or "（不调用）"
        actual = " → ".join(row["actual_tools"]) or "（不调用）"
        lines.append(
            f"| {index} | {question} | {expected} | {actual} | "
            f"{'✅' if row['tool_match'] else '❌'} | "
            f"{'✅' if row['answer_match'] else '❌'} | "
            f"{'通过' if row['success'] else '失败'} |"
        )
    lines.extend([
        "",
        "## 备注",
        "",
        "- 离线模式由规则规划器驱动，只用于验证 harness/工具/评测链路，不代表大模型能力。",
        "- 第 12 条「无需工具」只检查是否乱调工具，不评价回答质量。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="工具调用小型评测")
    parser.add_argument("--backend", choices=["auto", "offline", "llm"], default="auto")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    try:
        result = evaluate(args.backend, args.max_steps)
    except LLMConfigError as exc:
        print(f"无法运行真实模型评测：{exc}", file=sys.stderr)
        print("提示：去掉 --backend llm，或先配置 LLM_API_KEY。", file=sys.stderr)
        return 2

    print(f"后端：{result['backend']}")
    print(f"{'#':>2}  {'工具':<28} {'结果':<6} 问题")
    for index, row in enumerate(result["rows"], start=1):
        tools = "→".join(row["actual_tools"]) or "-"
        print(f"{index:>2}  {tools:<28} {'通过' if row['success'] else '失败':<6} {row['question']}")

    total = result["total"]
    print(
        f"\n汇总：{result['success']}/{total} 成功；"
        f"工具序列 {result['tool_exact']}/{total}；"
        f"答案命中 {result['answer_hit']}/{total}；"
        f"平均 {result['avg_steps']} 步"
    )

    if not args.no_save:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "eval" / "results"
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"eval_{stamp}.json"
        md_path = output_dir / f"eval_{stamp}.md"
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(render_markdown(result), encoding="utf-8")
        print(f"结果已保存：{json_path.relative_to(ROOT)}、{md_path.relative_to(ROOT)}")

    return 0 if result["success"] == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
