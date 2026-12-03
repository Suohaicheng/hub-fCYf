#!/usr/bin/env python
"""生成逐样本轨迹表与典型样本，供人工复查。

产物：
  trace_val.csv   4,316 行 x 每轮 sim/pred/err，外加是否翻转
  examples.md     学会了 / 始终没学会 / 新出现 的典型样本（各 10 条）
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import load_jsonl     # noqa: E402

RUNS = HERE / "runs"
ROUNDS = [("R1", "R1-converge", "R1_val"),
          ("R2err", "R2-errors", "R2-errors_val"),
          ("R2e45", "R2-errors45", "R2-errors45_val"),
          ("R2ctrl", "R2-ctrl-random", "R2-ctrl-random_val"),
          ("R3", "R3-errors45", "R3-45_val")]


def main():
    rows = load_jsonl(HERE.parent.parent / "data" / "afqmc" / "validation.jsonl")
    labels = np.array([int(r["label"]) for r in rows])
    sims, preds = {}, {}
    for name, d, tag in ROUNDS:
        m = json.loads((RUNS / d / "errors" / f"{tag}_metrics.json").read_text(encoding="utf-8"))
        z = np.load(RUNS / d / "errors" / f"{tag}_sims.npz")
        sims[name] = z["sims"]
        preds[name] = (z["sims"] >= m["threshold"]).astype(int)

    cols = ["idx", "label", "sentence1", "sentence2"]
    for name, _, _ in ROUNDS:
        cols += [f"sim_{name}", f"pred_{name}", f"err_{name}"]
    cols += ["flip_R1_to_R2e45", "flip_R1_to_R2err", "flip_R2e45_to_R3"]

    def err(p, y):
        if p == y:
            return "ok"
        return "FP" if (p == 1 and y == 0) else "FN"

    with open(HERE / "trace_val.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, r in enumerate(rows):
            y = int(labels[i])
            row = [i, y, r["sentence1"], r["sentence2"]]
            for name, _, _ in ROUNDS:
                row += [round(float(sims[name][i]), 5), int(preds[name][i]), err(int(preds[name][i]), y)]
            row += [
                err(int(preds["R1"][i]), y) + "->" + err(int(preds["R2e45"][i]), y),
                err(int(preds["R1"][i]), y) + "->" + err(int(preds["R2err"][i]), y),
                err(int(preds["R2e45"][i]), y) + "->" + err(int(preds["R3"][i]), y),
            ]
            w.writerow(row)

    # 典型样本（用 R1 -> R2e45，这个臂还能学到东西）
    a, b = "R1", "R2e45"
    ea = np.array([err(int(p), int(y)) for p, y in zip(preds[a], labels)])
    eb = np.array([err(int(p), int(y)) for p, y in zip(preds[b], labels)])
    lines = ["# v3 典型样本（R1 → R2-err45）", "",
             "> 完整 4,316 条见 trace_val.csv；错例全量见 runs/*/errors/*.csv", ""]

    def block(title, mask, note):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return
        lines.extend([f"## {title}（{len(idx)} 条，取分数变化最大的 10 条）", "", note, "",
                      "| # | 标签 | sim R1 | sim R2 | Δ | 真学会? | 句子A | 句子B |",
                      "|---:|---:|---:|---:|---:|---|---|---|"])
        d = sims[b][idx] - sims[a][idx]
        order = idx[np.argsort(d)]            # 分数下降最多的排前面（真正的"学会"）
        for i in order[:10]:
            delta = sims[b][i] - sims[a][i]
            tag = "真" if delta < 0 else "阈值假象"
            lines.append(f"| {i} | {int(labels[i])} | {sims[a][i]:.3f} | {sims[b][i]:.3f} | "
                         f"{delta:+.3f} | {tag} | {rows[i]['sentence1'][:30]} | {rows[i]['sentence2'][:30]} |")
        lines.append("")

    block("学会了（原 FP → 变对）", (ea == "FP") & (eb == "ok"),
          "FP = 真负例被判相似。Δ<0 才是真把它推远；Δ>0 却变对，说明是阈值被抬高造成的假象。")
    block("始终没学会（原 FN → 仍错）", (ea == "FN") & (eb == "FN"),
          "FN = 真正例被判不相似，即同义异词。这类是任务真正的难点。")
    block("新出现的错（原对 → 现错）", (ea == "ok") & (eb != "ok"),
          "新增错误说明模型为了修旧的错，牺牲了原本对的样本。")
    block("FP 学会但其实是被整体推高（全判负臂）",
          (np.array([err(int(p), int(y)) for p, y in zip(preds["R1"], labels)]) == "FP")
          & (np.array([err(int(p), int(y)) for p, y in zip(preds["R2err"], labels)]) == "ok"),
          "注意：这一组在 R2-err 里 sim 几乎都接近 1.0，是阈值被推到 1.0 造成的假象。")
    (HERE / "examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("trace_val.csv rows:", len(rows))
    print("examples.md written")


if __name__ == "__main__":
    main()
