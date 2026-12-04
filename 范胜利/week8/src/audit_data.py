"""数据体检：规模、标签分布、句长分布、重复/空值 —— 输出 outputs/report/data_audit.json"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dataio  # noqa: E402


def pct(x, y):
    return round(100 * x / y, 2) if y else 0.0


def main():
    audit = {"files": {}, "checks": {}}
    all_rows = {}
    for split in ("train", "validation", "test"):
        rows = dataio.load_jsonl(dataio.DATA_DIR / f"{split}.jsonl")
        all_rows[split] = rows
        lab = Counter(r["label"] for r in rows)
        L1 = [len(r["sentence1"]) for r in rows]
        L2 = [len(r["sentence2"]) for r in rows]
        Lp = [a + b for a, b in zip(L1, L2)]
        audit["files"][split] = {
            "n": len(rows),
            "labels": {str(k): v for k, v in sorted(lab.items())},
            "pos_rate_pct": pct(lab.get(1, 0), len(rows)),
            "len_s1": {"mean": round(statistics.mean(L1), 1), "p50": statistics.median(L1),
                       "p95": round(sorted(L1)[int(0.95 * len(L1))], 1), "max": max(L1)},
            "len_s2": {"mean": round(statistics.mean(L2), 1), "p50": statistics.median(L2),
                       "p95": round(sorted(L2)[int(0.95 * len(L2))], 1), "max": max(L2)},
            "len_pair": {"mean": round(statistics.mean(Lp), 1), "p95": round(sorted(Lp)[int(0.95 * len(Lp))], 1)},
        }

    tr, va = all_rows["train"], all_rows["validation"]
    audit["checks"] = {
        "empty_text": sum(1 for r in tr + va if not r["sentence1"].strip() or not r["sentence2"].strip()),
        "exact_dup_pairs_train": len(tr) - len({(r["sentence1"], r["sentence2"]) for r in tr}),
        "label_missing": sum(1 for r in tr + va if r["label"] not in (0, 1)),
        "test_label_value": sorted({r["label"] for r in all_rows["test"]}),
        "train_val_s1_overlap_pct": pct(len({r["sentence1"] for r in va} & {r["sentence1"] for r in tr}),
                                       len({r["sentence1"] for r in va})),
        "note": "test.jsonl 无标签（label=-1），仅用于产出预测文件，不参与任何评测",
    }
    # 重复句对跨集合检查（同句对在 train 与 val 同时出现会造成泄漏）
    tr_pairs = {(r["sentence1"], r["sentence2"]) for r in tr}
    va_pairs = {(r["sentence1"], r["sentence2"]) for r in va}
    audit["checks"]["pair_overlap_train_val"] = len(tr_pairs & va_pairs)

    out = ROOT / "outputs" / "report" / "data_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print("saved →", out)


if __name__ == "__main__":
    main()
