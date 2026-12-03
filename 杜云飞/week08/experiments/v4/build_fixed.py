"""按人工判定校准出的规则修正训练集标签（只改 负例→正例，且只在模型判高分时）。

规则来源：500 条人工判定（见 audit/judged.csv）。FP 的 sim>=0.96 档精确率 95%（74/78），
是"可安全翻转"的最高精度档；sim>=0.94 档精确率 86%（171/200）。两档各做一个训练集。
FN 方向（正例→负例）最高只有 62% 精确率，风险太大，**不翻**。
"""
import csv, json
from collections import Counter
from pathlib import Path

ROOT = Path("data")
rows = [json.loads(l) for l in open(ROOT / "afqmc/train.jsonl", encoding="utf-8") if l.strip()]
fp = {r["idx"]: r for r in csv.DictReader(open("experiments/v3_hardneg/runs/R1-converge/errors/R1_train_errors.csv", encoding="utf-8-sig")) if r["err"] == "FP"}

for tag, th in (("fix_v1", 0.96), ("fix_v2", 0.94)):
    dst = ROOT / f"afqmc_{tag}"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "validation.jsonl").write_text((ROOT / "afqmc/validation.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (dst / "test.jsonl").write_text((ROOT / "afqmc/test.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    flips, out = [], []
    for r in rows:
        i = str(rows.index(r)) if False else None
        out.append(r)
    # 用 enumerate 重新来一遍（上面保证顺序）
    out = []
    for i, r in enumerate(rows):
        e = fp.get(str(i))
        if e is not None and int(r["label"]) == 0 and float(e["sim"]) >= th:
            flips.append({"idx": i, "sim": e["sim"], "s1": r["sentence1"], "s2": r["sentence2"]})
            r = {**r, "label": 1, "fixed_from": 0}
        out.append(r)
    with open(dst / "train.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "fixed_from"}, ensure_ascii=False) + "\n")
    pos = sum(1 for r in out if int(r["label"]) == 1)
    info = {"tag": tag, "threshold": th, "orig_rows": len(rows), "flipped": len(flips),
            "new_pos": pos, "new_pos_rate": round(pos / len(out) * 100, 2),
            "note": "只把 负例 且 R1 相似度>=阈值 的样本改为正例；验证集不动"}
    (dst / "FIXINFO.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(dst / "flips.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["idx", "sim", "s1", "s2"]); w.writeheader(); w.writerows(flips)
    print(json.dumps(info, ensure_ascii=False))
