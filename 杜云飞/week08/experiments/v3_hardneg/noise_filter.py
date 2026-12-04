#!/usr/bin/env python
"""按"字面几乎一样但标 0"筛出疑似噪声负例，产出一份清洗后的训练集（只删不改标签）。

口径：删掉 负例 且 字符 Jaccard >= th 的样本（默认 0.6，对应训练集 1,510 条 / 6.4%）。
为什么不改标签：改标签等于用模型/规则替人做标注决定，会污染评估；删除是更保守的处理。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import load_jsonl      # noqa: E402


def norm(s):
    return re.sub(r"[\s，。？！、,.?!*]+", "", s).lower()


def jac(a, b):
    A, B = set(norm(a)), set(norm(b))
    return len(A & B) / max(1, len(A | B))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--dst", required=True)
    ap.add_argument("--jaccard", type=float, default=0.6)
    ap.add_argument("--mining_json", required=True)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    rows = load_jsonl(src / "train.jsonl")
    kept, dropped = [], []
    for r in rows:
        if int(r["label"]) == 0 and jac(r["sentence1"], r["sentence2"]) >= args.jaccard:
            dropped.append(r)
        else:
            kept.append(r)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("validation.jsonl", "test.jsonl"):
        if (src / name).exists():
            (dst / name).write_text((src / name).read_text(encoding="utf-8"), encoding="utf-8")
    with open(dst / "train.jsonl", "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"src": str(src), "dst": str(dst), "jaccard_threshold": args.jaccard,
            "orig_rows": len(rows), "kept": len(kept), "dropped": len(dropped),
            "dropped_pct": round(len(dropped) / len(rows) * 100, 2),
            "note": "只删除 负例 且 字符Jaccard>=阈值 的样本；不改标签、不动验证集"}
    Path(args.mining_json).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
