"""给 30 条 API zero-shot 结果算 bootstrap CI 与分层构成。

为什么单独算：llm_compare_results.json 只存了 30 条明细和点估计（acc 0.8667 / f1_pos 0.75），
n=30 的 95% CI 宽度接近 ±0.2，不写 CI 就没法和 BERT 的 0.67 比较。
顺带核对这 30 条的正负构成（是不是抽样偏了）。
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
p = ROOT / "experiments/v1/runs/llm-compare-deepseek/llm_compare_results.json"
d = json.loads(p.read_text(encoding="utf-8"))
rows = d["results"]
y = np.array([int(r["label"]) for r in rows])
pr = np.array([int(r["pred"]) for r in rows])
rng = np.random.default_rng(42)
boot_acc, boot_f1 = [], []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    boot_acc.append(accuracy_score(y[i], pr[i]))
    boot_f1.append(f1_score(y[i], pr[i], average="binary", zero_division=0))
out = {
    "n": int(len(y)),
    "pos": int(y.sum()), "neg": int((1 - y).sum()),
    "pred_pos": int(pr.sum()),
    "acc": float(accuracy_score(y, pr)),
    "acc_ci": [float(np.percentile(boot_acc, 2.5)), float(np.percentile(boot_acc, 97.5))],
    "f1_pos": float(f1_score(y, pr, average="binary", zero_division=0)),
    "f1_pos_ci": [float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5))],
    "n_fail": int(d["metrics"].get("n_fail", 0)),
    "note": "30 条，抽样是否随机/可复现无法从产物确认（脚本无 seed 落盘）；仅作参考点",
}
print(json.dumps(out, ensure_ascii=False, indent=2))
(Path(__file__).parent / "api30_ci.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
