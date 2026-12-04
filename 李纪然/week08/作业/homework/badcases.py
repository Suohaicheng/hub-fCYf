"""
Bad case 分析：直接读 outputs/results/*.json 里的逐对分数，不重新跑模型

两类错误：
  FP（误判为相似）：标负但分数 >= 阈值 —— 词面重叠、同主题不同意图
  FN（漏判相似）：标正但分数 < 阈值 —— 同义改写、词面不重叠

按「离阈值多远」排序，挑最自信的错误（模型坚信而不只是擦边），最能说明模型短板。

用法：python badcases.py --run bi_bert_cosine --run cross_bert --top 8
产物：docs/BADCASES.md
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data import load_pairs
from common.paths import RESULT_DIR


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="结果里的 run 名，可重复")
    ap.add_argument("--split", default="lcqmc_test")
    ap.add_argument("--top", default=8, type=int)
    ap.add_argument("--out", default="docs/BADCASES.md")
    return ap.parse_args()


def analyze(run, split, top):
    path = RESULT_DIR / f"{run}.json"
    if not path.exists():
        print(f"[skip] {run}: 没有 {path.name}")
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    key = split
    if key not in d["datasets"]:
        print(f"[skip] {run}: 没有 {key}")
        return None
    block = d["datasets"][key]
    scores = block["scores"]
    labels = block["labels"]
    thr = block["frozen"]["threshold"]

    dataset = block["dataset"]
    split_name = block["split"]
    rows = load_pairs(dataset, split_name)
    assert len(rows) == len(scores), (len(rows), len(scores))

    fps, fns = [], []
    for i, (s, y) in enumerate(zip(scores, labels)):
        pred = 1 if s >= thr else 0
        if pred == 1 and y == 0:
            fps.append((s - thr, i, s))
        elif pred == 0 and y == 1:
            fns.append((thr - s, i, s))
    fps.sort(reverse=True)
    fns.sort(reverse=True)

    def table(items):
        lines = ["| # | sentence1 | sentence2 | label | score | 离阈值 |", "|---|---|---|---:|---:|---:|"]
        for k, (dist, i, s) in enumerate(items[:top], 1):
            r = rows[i]
            a = r["sentence1"].replace("|", "\\|")
            b = r["sentence2"].replace("|", "\\|")
            if len(a) > 60:
                a = a[:60] + "…"
            if len(b) > 60:
                b = b[:60] + "…"
            lines.append(f"| {k} | {a} | {b} | {r['label']} | {s:.3f} | {dist:+.3f} |")
        return "\n".join(lines)

    return {
        "run": run, "n": len(rows), "thr": thr, "n_fp": len(fps), "n_fn": len(fns),
        "fp_table": table(fps), "fn_table": table(fns),
    }


def main():
    args = parse_args()
    runs = args.run or ["bi_bert_cosine", "cross_bert"]
    parts = ["# Bad Case 分析\n",
             "> 自动生成：读 `outputs/results/<run>.json` 的逐对分数，按「离阈值多远」排序。\n"]
    for run in runs:
        res = analyze(run, args.split, args.top)
        if not res:
            continue
        parts.append(f"\n## {run}（{args.split}，阈值 {res['thr']:.3f}）\n")
        parts.append(f"FP {res['n_fp']} 条 / FN {res['n_fn']} 条（共 {res['n']:,} 对）。\n")
        parts.append("\n### FP：标负被判相似（最自信的错）\n")
        parts.append(res["fp_table"])
        parts.append("\n\n### FN：标正被判不相似（漏召回）\n")
        parts.append(res["fn_table"])
        parts.append("\n")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
