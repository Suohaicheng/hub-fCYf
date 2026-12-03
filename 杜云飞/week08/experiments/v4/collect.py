"""汇总所有模型的统一口径指标（供 REPORT_WEEK8 的表格）。"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from lib_v3 import find_threshold, load_jsonl
import numpy as np

def m(sims, labels):
    thr, _ = find_threshold(labels, sims)
    pred = (sims >= thr).astype(int)
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    pos, neg = sims[labels == 1], sims[labels == 0]
    return {"acc": float(accuracy_score(labels, pred)),
            "f1w": float(f1_score(labels, pred, average="weighted", zero_division=0)),
            "f1pos": float(f1_score(labels, pred, average="binary", zero_division=0)),
            "auc": float(roc_auc_score(labels, sims)), "thr": float(thr)}

rows = load_jsonl(ROOT / "data/afqmc/validation.jsonl")
y = np.array([int(r["label"]) for r in rows])
out = {}

# L0/L1
b = json.loads((ROOT / "experiments/v4/runs/baselines/baselines.json").read_text(encoding="utf-8"))
for x in b:
    out[x["method"]] = {"acc": x["accuracy"], "f1w": x["f1_weighted"], "f1pos": x["f1_pos"],
                        "auc": x["auc"], "thr": x["threshold"], "group": "L0/L1"}

# v4 训练 run
for d, name, grp in [("bi4-fixv1", "Bi4 清洗v1(78翻转)", "数据"),
                     ("bi4-fixv2", "Bi4 清洗v2(284翻转)", "数据"),
                     ("macbert12-e3", "MacBERT-12L 3ep", "基座"),
                     ("finbert12-e3", "FinBERT(mengzi)-12L 3ep", "基座")]:
    p = ROOT / "experiments/v4/runs" / d / "errors"
    mf = list(p.glob("*_metrics.json"))
    if mf:
        j = json.loads(mf[0].read_text(encoding="utf-8"))
        out[name] = {"acc": j["accuracy"], "f1w": j["f1_weighted"], "f1pos": j["f1_pos"],
                     "auc": j["auc"], "thr": j["threshold"], "group": grp}

# Qwen3 系列
for d, name, grp in [("qwen3emb", "Qwen3-0.6B(LM,mean-pool)", "生成式编码"),
                     ("qwen3embed", "Qwen3-Embedding-0.6B", "专用向量")]:
    p = ROOT / "experiments/v4/runs" / d / "metrics.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        out[name] = {"acc": j["accuracy"], "f1w": j["f1_weighted"], "f1pos": j["f1_pos"],
                     "auc": j["auc"], "thr": j["threshold"], "group": grp}

# 引用已有 run（v1/v2/v3）
for name, npz, key in [
    ("BiEncoder 4L triplet 7ep (R1)", ROOT / "experiments/v3_hardneg/runs/R1-converge/errors/R1_val_sims.npz", "BERT"),
    ("BiEncoder 12L cosine 3ep", ROOT / "experiments/v2/runs/analysis/scores/BiEncoder_12L_3ep.npz", "BERT"),
    ("CrossEncoder 4L 3ep (seed42)", ROOT / "experiments/v2/runs/analysis/scores/CrossEncoder_3ep_seed42.npz", "交互型"),
    ("BiEncoder 4L cosine 3ep", ROOT / "experiments/v2/runs/analysis/scores/BiEncoder_cosine_3ep.npz", "BERT")]:
    if npz.exists():
        z = np.load(npz)
        arr = z["scores"] if "scores" in z else z["sims"]
        out[name] = {**m(arr, z["labels"]), "group": key}

(ROOT / "experiments/v4/model_matrix.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{'模型':32s} {'ACC':>7s} {'F1w':>7s} {'F1pos':>7s} {'AUC':>7s}")
for k, v in sorted(out.items(), key=lambda x: -x[1]["acc"]):
    print(f"{k:32s} {v['acc']:.4f} {v['f1w']:.4f} {v['f1pos']:.4f} {v['auc']:.4f}")
