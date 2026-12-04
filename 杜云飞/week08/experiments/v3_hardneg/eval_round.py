#!/usr/bin/env python
"""单轮评估：打分 -> 阈值 -> 指标 -> 错例 CSV -> 难度/各向异性指标。

两种 split 的阈值规则不同（这是最容易搞错的地方）：
  validation : 在 val 上重搜阈值（报告主口径），同时可给 --fixed_threshold 看"沿用旧阈值"
  train      : 必须用 --fixed_threshold（用训练集自己搜阈值会让"训练集错例"失真）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import (BERT, anisotropy, export_errors, find_threshold,  # noqa: E402
                    load_biencoder, load_jsonl, metrics_at, score_pairs)
from transformers import BertTokenizer                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--split", choices=["train", "validation"], required=True)
    ap.add_argument("--tag", required=True, help="如 R1_val / R2_replace_train")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--fixed_threshold", type=float, default=None)
    ap.add_argument("--bert_path", default=BERT)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--do_anisotropy", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    model, device = load_biencoder(args.ckpt, args.bert_path)
    rows = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")

    sims, labels = score_pairs(model, rows, tokenizer, device, args.max_length)
    if args.split == "validation":
        thr, _ = find_threshold(labels, sims)
    else:
        thr = args.fixed_threshold
        if thr is None:
            raise SystemExit("train split 必须给 --fixed_threshold（不要用 train 自己搜阈值）")
    m = metrics_at(labels, sims, thr)
    m.update({"tag": args.tag, "split": args.split, "ckpt": args.ckpt,
              "threshold_searched": (args.split == "validation")})
    if args.fixed_threshold is not None and args.split == "validation":
        m["at_fixed_threshold"] = metrics_at(labels, sims, args.fixed_threshold)

    err = export_errors(rows, sims, thr, outdir, args.tag)
    m["errors"] = err
    np.savez_compressed(outdir / "errors" / f"{args.tag}_sims.npz", sims=sims, labels=labels)

    if args.do_anisotropy:
        sents = sorted({r["sentence1"] for r in rows})[:1000]
        mean_pair, eff_rank = anisotropy(model, tokenizer, device, sents, args.max_length)
        m.update({"aniso_mean_pairwise_cos": mean_pair, "effective_rank": eff_rank})

    (outdir / "errors" / f"{args.tag}_metrics.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k != "errors"}, ensure_ascii=False, indent=2))
    print("errors:", json.dumps(err, ensure_ascii=False))


if __name__ == "__main__":
    main()
