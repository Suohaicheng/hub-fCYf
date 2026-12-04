"""双阈值分析（PPT 07）：高置信自动 / 灰区人工 / 低分拒绝。

输入：已有模型的 val 分数（analysis 的 npz），不重训。
输出：不同 high/low 组合下的 自动覆盖率、自动区错误率、灰区比例、拒绝比例。
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from lib_v3 import find_threshold

SCORES = ROOT / "experiments/v2/runs/analysis/scores"
targets = {"BiEncoder 3ep (4L)": "BiEncoder_cosine_3ep.npz",
           "BiEncoder 12L 3ep": "BiEncoder_12L_3ep.npz",
           "CrossEncoder 3ep seed42": "CrossEncoder_3ep_seed42.npz"}

def analyse(name, path):
    z = np.load(path)
    s, y = z["scores"], z["labels"]
    thr, _ = find_threshold(y, s)
    pred = (s >= thr).astype(int)
    acc = float((pred == y).mean())
    rows = []
    for high in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        for low in (0.10, 0.20, 0.30, 0.40):
            if low >= high: continue
            auto = (s >= high) | (s < low)          # 模型敢自己决定的两端
            gray = ~auto
            if auto.sum() == 0: continue
            acc_auto = float((pred[auto] == y[auto]).mean())
            rows.append({"high": high, "low": low,
                         "coverage_auto": float(auto.mean()),
                         "gray_rate": float(gray.mean()),
                         "acc_on_auto": acc_auto,
                         "acc_all": acc})
    return {"model": name, "threshold": thr, "acc_all": acc, "grid": rows}

out = {"note": "分数是 (cos+1)/2 重标后的值；auto = s>=high 或 s<low（判正或判负都算敢决定）",
       "models": []}
for name, f in targets.items():
    p = SCORES / f
    if p.exists():
        out["models"].append(analyse(name, p))
Path("experiments/v4/dual_threshold.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

for m in out["models"]:
    print(f"\n== {m['model']}  全量ACC={m['acc_all']:.4f}  单阈值={m['threshold']:.2f} ==")
    print("  high low 自动覆盖  灰区  自动区ACC")
    # 只打印"自动覆盖>=70%"里自动区ACC最高的几行
    good = [r for r in m["grid"] if r["coverage_auto"] >= 0.70]
    good.sort(key=lambda r: -r["acc_on_auto"])
    for r in good[:6]:
        print(f"  {r['high']:.2f} {r['low']:.2f}   {r['coverage_auto']*100:5.1f}%  {r['gray_rate']*100:5.1f}%   {r['acc_on_auto']:.4f}")
