"""生成标注复核样本（500 条）：400 条来自 train（用于修训练集）+ 100 条来自 val（只做诊断）。
分层：FP 取相似度最高的（最像同义）、FN 取相似度最低的（最不像同义）。
输出 audit/list.csv（供逐条判定），judge/ 目录后续写入我的判定。
"""
import csv, json, random
from pathlib import Path
rng = random.Random(42)
out = Path("experiments/v4/audit"); out.mkdir(parents=True, exist_ok=True)

def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))

sel = []
tr = load("experiments/v3_hardneg/runs/R1-converge/errors/R1_train_errors.csv")
fp = sorted([r for r in tr if r["err"] == "FP"], key=lambda r: -float(r["sim"]))
fn = sorted([r for r in tr if r["err"] == "FN"], key=lambda r: float(r["sim"]))
for i, r in enumerate(fp[:200]):
    sel.append({"split": "train", "kind": "FP", "sim": r["sim"], "label": 0,
                "s1": r["sentence1"], "s2": r["sentence2"], "src_idx": r["idx"]})
for i, r in enumerate(fn[:200]):
    sel.append({"split": "train", "kind": "FN", "sim": r["sim"], "label": 1,
                "s1": r["sentence1"], "s2": r["sentence2"], "src_idx": r["idx"]})
va = load("experiments/v3_hardneg/runs/R1-converge/errors/R1_val_errors.csv")
vfp = sorted([r for r in va if r["err"] == "FP"], key=lambda r: -float(r["sim"]))
vfn = sorted([r for r in va if r["err"] == "FN"], key=lambda r: float(r["sim"]))
for r in vfp[:50] + vfn[:50]:
    sel.append({"split": "val", "kind": r["err"], "sim": r["sim"], "label": int(r["label"]),
                "s1": r["sentence1"], "s2": r["sentence2"], "src_idx": r["idx"]})
for i, r in enumerate(sel):
    r["audit_id"] = f"A{i+1:03d}"
with open(out / "list.csv", "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["audit_id", "split", "kind", "sim", "label", "s1", "s2", "src_idx"])
    w.writeheader(); w.writerows(sel)
print("samples:", len(sel), "train:", sum(1 for s in sel if s["split"]=="train"), "val:", sum(1 for s in sel if s["split"]=="val"))
print("FP:", sum(1 for s in sel if s["kind"]=="FP"), "FN:", sum(1 for s in sel if s["kind"]=="FN"))
