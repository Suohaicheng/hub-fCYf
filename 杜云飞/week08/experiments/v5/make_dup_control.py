"""E3 的对照：只把正例重复到同样的比例（不生成任何新文本），用来分离
"增强带来了多样性" 与 "只是把先验改了"。
"""
import json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
src = ROOT / "data/afqmc"
rng = random.Random(42)
rows = [json.loads(l) for l in open(src / "train.jsonl", encoding="utf-8") if l.strip()]
pos_idx = [i for i, r in enumerate(rows) if int(r["label"]) == 1]
n_add = 3171                       # 与 afqmc_aug 保持一致
pick = rng.sample(pos_idx, n_add)
out = rows + [rows[i] for i in pick]
dst = ROOT / "data/afqmc_dup"
dst.mkdir(parents=True, exist_ok=True)
with open(dst / "train.jsonl", "w", encoding="utf-8") as fh:
    for r in out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
for name in ("validation.jsonl", "test.jsonl"):
    (dst / name).write_text((src / name).read_text(encoding="utf-8"), encoding="utf-8")
info = {"orig_rows": len(rows), "duplicated": n_add, "final_rows": len(out),
        "final_pos_rate": round(sum(1 for r in out if int(r["label"]) == 1) / len(out) * 100, 2),
        "note": "只重复原始正例，不生成新文本；与 afqmc_aug 同比例，用来分离'先验变化'与'增强多样性'"}
(dst / "FIXINFO.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(info, ensure_ascii=False))
