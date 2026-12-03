import json, statistics as st
from pathlib import Path

pairs = json.loads(Path("experiments/v2/runs/analysis/pairs.json").read_text(encoding="utf-8"))
print("=== v2 的 12 组配对比较：显著性 ===")
n_acc_sig = n_f1_sig = 0
for p in pairs:
    a, f = p["delta_acc"], p["delta_f1_pos"]
    acc_sig = (a["lo"] > 0) or (a["hi"] < 0)
    f_sig = (f["lo"] > 0) or (f["hi"] < 0)
    n_acc_sig += acc_sig; n_f1_sig += f_sig
    print(f'{p["label"][:28]:30s} dACC={a["mean"]:+.4f} CI宽={a["hi"]-a["lo"]:.4f} {"显著" if acc_sig else "跨0  "} | '
          f'dF1p={f["mean"]:+.4f} CI宽={f["hi"]-f["lo"]:.4f} {"显著" if f_sig else "跨0"}')
print(f"\nACC 显著: {n_acc_sig}/{len(pairs)}   F1(pos) 显著: {n_f1_sig}/{len(pairs)}")

print("\n=== 3 seed 的波动（v2 §3）===")
mm = json.loads(Path("experiments/v4/model_matrix.json").read_text(encoding="utf-8"))
print(f'{"模型":32s} {"ACC":>7s} {"F1pos":>7s}')
for k, v in sorted(mm.items(), key=lambda x: -x[1]["acc"]):
    print(f'{k:32s} {v["acc"]:.4f} {v["f1pos"]:.4f}')

print("\n=== 天花板线索 ===")
print("多数类基线 0.6900；最好的单模型 ACC 0.7187 → 只比'全判负'高 2.9 点")
print("最好 F1(正例) 0.5636（Qwen3-Emb 零样本）/ 0.5588（MacBERT）")
print("val 中 sim>=0.94 的负例 34 条（0.79%）已确认大部分标错 → 噪声上限约 0.8pt")
