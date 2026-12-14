# -*- coding: utf-8 -*-
"""评测往期模型 + Agent 编排效果，生成 outputs/model_eval.{json,md}。

用法：
    python scripts/evaluate.py --limit 200 --gen 30
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.model.transformer import (  # noqa: E402
    ASSISTANT, END, PAD, USER, build_from_checkpoint, encode, generate, torch_load,
)
from agent.model.runtime import DEFAULT_CKPT  # noqa: E402

DATA = ROOT / "data" / "sft_val.jsonl"
OUT = ROOT / "outputs"


def load_rows(limit: int = 0):
    rows = [json.loads(line) for line in DATA.open(encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def build_example(row, char2idx, seq_len):
    prompt = [USER] + encode(row.get("instruction", ""), char2idx) + [ASSISTANT]
    answer = encode(row.get("output", ""), char2idx) + [END]
    ids = prompt + answer
    labels = [-100] * (len(prompt) - 1) + answer + [-100]
    if len(ids) > seq_len:
        ids = ids[:seq_len]
        labels = labels[:seq_len]
        ids[-1] = END
        labels[-2] = END
        labels[-1] = -100
    return ids, labels


def pad_batch(samples, pad=PAD):
    width = max(len(ids) for ids, _ in samples)
    x = [[pad] * width for _ in samples]
    y = [[-100] * width for _ in samples]
    for i, (ids, labels) in enumerate(samples):
        x[i][:len(ids)] = ids
        y[i][:len(labels)] = labels
    return x, y


def evaluate_model(model, args, ckpt, rows, seq_len, batch_size=32):
    import torch
    import torch.nn.functional as F

    samples = [build_example(row, ckpt["char2idx"], seq_len) for row in rows]
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    first_hit = 0
    first_total = 0

    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            x, y = pad_batch(batch)
            x_t = torch.tensor(x, dtype=torch.long)
            y_t = torch.tensor(y, dtype=torch.long)
            logits = model(x_t)
            shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
            shift_labels = y_t[:, 1:].reshape(-1)
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100,
                                   reduction="sum")
            valid = shift_labels.ne(-100)
            total_loss += float(loss)
            total_tokens += int(valid.sum())
            pred = shift_logits.argmax(-1)
            correct += int((pred[valid] == shift_labels[valid]).sum())

            # 第一个回答字：labels 中第一个非 -100 的位置
            for ids, labels in batch:
                first = next((i for i, value in enumerate(labels) if value != -100), None)
                if first is None or first == 0:
                    continue
                step_logits = model(torch.tensor([ids[:first]], dtype=torch.long))[0, -1]
                first_hit += int(int(step_logits.argmax()) == labels[first])
                first_total += 1

    avg_loss = total_loss / max(1, total_tokens)
    return {
        "rows": len(rows),
        "answer_tokens": total_tokens,
        "token_accuracy": correct / max(1, total_tokens),
        "first_token_accuracy": first_hit / max(1, first_total),
        "loss": avg_loss,
        "ppl": math.exp(min(avg_loss, 20)),
    }


def evaluate_generation(model, char2idx, idx2char, rows, seq_len, n, device):
    import torch

    exact = 0
    latencies = []
    outputs = []
    for row in rows[:n]:
        t0 = time.perf_counter()
        text = generate(model, char2idx, idx2char, row["instruction"],
                        max_new=min(64, seq_len), temperature=0.0, top_k=0,
                        device=device, rep_penalty=1.3)
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)
        if text.strip() == row["output"].strip():
            exact += 1
        outputs.append({
            "instruction": row["instruction"],
            "reference": row["output"],
            "prediction": text,
        })
    latencies.sort()
    return {
        "n": len(outputs),
        "exact_match": exact / max(1, len(outputs)),
        "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else 0,
        "latency_ms_p95": round(latencies[int(len(latencies) * 0.95) - 1], 1) if latencies else 0,
        "samples": outputs[:10],
    }


def evaluate_agent():
    from agent.factory import build_agent
    from agent.model.runtime import LocalChatModel

    cases = [
        {
            "query": "计算 23、45、67、89、12 的平均数和标准差",
            "must": ["47.2", "28.1737"],
            "must_not": [],
            "tools": ["calculator"],
        },
        {
            "query": "统计这段话有多少字：人工智能正在改变我们的工作方式。",
            "must": ["16", "中文 **15**"],
            "must_not": [],
            "tools": ["text_stats"],
        },
        {
            "query": "介绍一下杭州",
            "must": ["杭州", "西湖"],
            "must_not": ["高铁塔"],
            "tools": ["knowledge_search"],
        },
        {
            "query": "请解释一下什么是 NLP",
            "must": ["自然语言处理", "人工智能"],
            "must_not": ["岛屿"],
            "tools": ["knowledge_search"],
        },
        {
            "query": "计算 200 打 8 折后的价格，并用一句话说明",
            "must": ["160"],
            "must_not": ["反义词"],
            "tools": ["calculator"],
        },
    ]
    agent = build_agent(planner="rules", device="cpu")
    model = LocalChatModel.get(device="cpu", max_new=64)
    results = []
    for case in cases:
        t0 = time.perf_counter()
        result = agent.run(case["query"])
        elapsed = (time.perf_counter() - t0) * 1000
        passed = all(token in result.answer for token in case["must"]) and \
            all(token not in result.answer for token in case["must_not"])
        baseline = model.generate(case["query"], max_new=64).text
        baseline_passed = all(token in baseline for token in case["must"]) and \
            all(token not in baseline for token in case["must_not"])
        results.append({
            "query": case["query"],
            "passed": passed,
            "elapsed_ms": round(elapsed, 1),
            "tools_used": result.tools_used,
            "answer": result.answer,
            "warnings": result.warnings,
            "model_only_passed": baseline_passed,
            "model_only_answer": baseline,
        })
    return {
        "cases": results,
        "passed": sum(1 for item in results if item["passed"]),
        "model_only_passed": sum(1 for item in results if item["model_only_passed"]),
        "total": len(results),
    }


def to_markdown(report):
    model = report["model"]
    gen = report["generation"]
    agent = report["agent"]
    lines = [
        "# week9 模型与 Agent 评测",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 设备：{report['device']}；验证集：{model['rows']} 条",
        f"- 模型：week5 `sft_best.pt`，{report['params']:,} 参数，字表 "
        f"{report['vocab_size']}，{report['layers']} 层 / d_model={report['d_model']}",
        "",
        "## 1. 语言模型指标（teacher forcing）",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 回答段 token 准确率 | {model['token_accuracy']:.2%} |",
        f"| 第一个回答字准确率 | {model['first_token_accuracy']:.2%} |",
        f"| 回答段 loss | {model['loss']:.4f} |",
        f"| PPL | {model['ppl']:.2f} |",
        f"| 有效 token 数 | {model['answer_tokens']:,} |",
        "",
        "## 2. 贪心生成指标",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 测试条数 | {gen['n']} |",
        f"| 完全匹配率 | {gen['exact_match']:.2%} |",
        f"| 单条生成延迟 P50 | {gen['latency_ms_p50']} ms |",
        f"| 单条生成延迟 P95 | {gen['latency_ms_p95']} ms |",
        "",
        "> 完全匹配率低是小模型的能力边界；本项目用工具调用与输出校验来兜底，"
        "而不是让模型承担精确计算和事实问答。",
        "",
        "## 3. Agent 端到端用例",
        "",
        "| # | 问题 | Agent 通过 | 模型单独通过 | 工具 | 耗时 |",
        "|---:|---|:---:|:---:|---|---:|",
    ]
    for i, case in enumerate(agent["cases"], 1):
        tools = " → ".join(case["tools_used"]) or "—"
        lines.append(
            f"| {i} | {case['query']} | {'✅' if case['passed'] else '❌'} | "
            f"{'✅' if case['model_only_passed'] else '❌'} | "
            f"`{tools}` | {case['elapsed_ms']} ms |"
        )
    lines += [
        "",
        f"Agent 通过：**{agent['passed']}/{agent['total']}**；"
        f"同一批问题只让 `local_lm` 回答：**{agent['model_only_passed']}/{agent['total']}**。"
        "用例同时检查“必须出现”的精确结果与“必须不出现”的模型幻觉片段。",
        "",
        "## 4. 生成样例",
        "",
    ]
    for item in gen["samples"][:5]:
        lines += [
            f"**指令**：{item['instruction']}",
            "",
            f"- 参考：{item['reference']}",
            f"- 模型：{item['prediction']}",
            "",
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--gen", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(4)
    rows = load_rows(args.limit)
    ckpt = torch_load(str(DEFAULT_CKPT), "cpu")
    model, model_args = build_from_checkpoint(ckpt, args.device)
    seq_len = int(model_args["seq_len"])

    print(f"验证集 {len(rows)} 条，设备 {args.device}，开始 teacher forcing 评测…")
    metrics = evaluate_model(model, model_args, ckpt, rows, seq_len)
    print("生成评测…")
    generation = evaluate_generation(
        model, ckpt["char2idx"], ckpt["idx2char"], rows, seq_len, args.gen, args.device
    )
    print("Agent 用例…")
    agent = evaluate_agent()

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": args.device,
        "params": sum(p.numel() for p in model.parameters()),
        "vocab_size": len(ckpt["char2idx"]),
        "layers": model_args["layers"],
        "d_model": model_args["d_model"],
        "model": metrics,
        "generation": generation,
        "agent": agent,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "model_eval.md").write_text(to_markdown(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("params", "model", "generation", "agent")},
                     ensure_ascii=False, indent=2)[:4000])
    print(f"\n已写入 {OUT / 'model_eval.md'}")


if __name__ == "__main__":
    main()
