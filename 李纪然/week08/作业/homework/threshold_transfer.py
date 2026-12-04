"""
阈值迁移分析：把「在 LCQMC val 上标定的阈值」统一搬到 test / BQ / AFQMC

为什么单独做这一步：
  evaluate.py 里 Cross 的 frozen 口径是 argmax(0.5)，而 Bi 的 frozen 是 val 上搜出来的
  余弦阈值 —— 两者对「阈值」的处理其实不对称。为了公平回答「换域后阈值还成不成立」，
  这里统一成同一条规则：**阈值只在 LCQMC val 上选，然后原样搬到目标集**，
  目标集的最优阈值只作为上限参考。

输入：outputs/results/<run>.json（里面已经存了逐对分数，不需要重新跑模型）
输出：docs/THRESHOLD_TRANSFER.md
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.metrics import binary_metrics
from common.paths import RESULT_DIR

TARGETS = ["lcqmc_test", "bq_validation", "afqmc_validation"]
PRETTY = {
    "bi_bert_cosine": "Bi·BERT·Cos", "bi_roberta_cosine": "Bi·RoBERTa·Cos",
    "bi_macbert_cosine": "Bi·MacBERT·Cos", "bi_bert_triplet": "Bi·BERT·Trip",
    "cross_bert": "Cross·BERT", "cross_roberta": "Cross·RoBERTa",
    "cross_macbert": "Cross·MacBERT", "bm25": "BM25", "jaccard": "Jaccard",
}
ORDER = list(PRETTY)


def main():
    rows = []
    for p in sorted(RESULT_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "datasets" not in d or "lcqmc_validation" not in d["datasets"]:
            continue
        run = d["run"]
        val = d["datasets"]["lcqmc_validation"]
        # 阈值只在 val 上选：优先用 val 的最优阈值（= 训练时标定的那个）
        val_thr = val["recalibrated"]["threshold"]

        rec = {"run": run, "val_thr": val_thr, "cells": {}}
        for key in TARGETS:
            if key not in d["datasets"]:
                continue
            blk = d["datasets"][key]
            scores = np.asarray(blk["scores"])
            labels = np.asarray(blk["labels"])
            pred = (scores >= val_thr).astype(int)
            m_t = binary_metrics(labels, pred)
            opt = blk["recalibrated"]
            rec["cells"][key] = {
                "transfer_f1w": m_t["f1_weighted"], "transfer_f1p": m_t["f1_pos"],
                "transfer_acc": m_t["accuracy"],
                "opt_thr": opt["threshold"], "opt_f1w": opt["f1_weighted"],
            }
        rows.append(rec)

    rows.sort(key=lambda r: ORDER.index(r["run"]) if r["run"] in ORDER else 99)

    L = ["# 阈值迁移：只在 LCQMC val 上标定，搬到其它数据集\n"]
    L.append("> 规则：阈值只在 LCQMC val 上选（Bi=余弦阈值，Cross=P(相似) 阈值），"
             "然后原样搬到 test / BQ / AFQMC；括号里是该数据集自己重新标定的最优阈值。\n")
    L.append("| 方法 | val 阈值 | LCQMC test | BQ val（域外） | AFQMC val（域外） |")
    L.append("|---|---:|---|---|---|")
    for r in rows:
        cells = []
        for key in TARGETS:
            c = r["cells"].get(key)
            if not c:
                cells.append("—")
                continue
            cells.append(f"{c['transfer_f1w']:.4f}（最优 {c['opt_f1w']:.4f} @ {c['opt_thr']:.3f}）")
        L.append(f"| {PRETTY.get(r['run'], r['run'])} | {r['val_thr']:.3f} | " + " | ".join(cells) + " |")

    L.append("\n## 读法\n")
    L.append("- 每一格左边是「val 阈值直接搬过去」的 F1(w)，右边是该数据集重标后的上限；")
    L.append("- 差值 = 阈值漂移造成的损失，BQ/AFQMC 两列同时也是**域外泛化**的损失（既换分布又换阈值）；")
    L.append("- Cross 在这里的阈值不再是 argmax(0.5)，而是和 Bi 一样在 val 上标定 —— 两种架构同一条规则。\n")

    out = ROOT / "docs" / "THRESHOLD_TRANSFER.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
