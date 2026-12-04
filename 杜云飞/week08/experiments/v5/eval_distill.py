"""补评蒸馏学生（12 层 ckpt 用 12 层模型加载）。"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
sys.path.insert(0, str(ROOT / "src"))
from lib_v3 import find_threshold, load_jsonl, metrics_at, score_pairs
from model import build_biencoder
from analyze_rounds import paired_delta
from transformers import BertTokenizer

BERT = "D:/AI_learn/Model/bert-base-chinese"
ck = torch.load(ROOT / "experiments/v5/runs/bi12-distill/ckpt/biencoder_triplet_best.pt",
                map_location="cpu", weights_only=False)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = build_biencoder(BERT, pool="mean", num_hidden_layers=12)
m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
tok = BertTokenizer.from_pretrained(BERT)
rows = load_jsonl(ROOT / "data/afqmc/validation.jsonl")
sims, y = score_pairs(m, rows, tok, dev)
thr, _ = find_threshold(y, sims)
kd = metrics_at(y, sims, thr)
z = np.load(ROOT / "experiments/v5/runs/stack-e1/scores.npz")
base = json.loads((ROOT / "experiments/v5/runs/stack-e1/fusion_clean.json").read_text(encoding="utf-8"))["singles"]["bi12"]
d = paired_delta(y, z["Xva"][:, 0], base["thr"], sims, thr)
print("蒸馏学生: acc=%.4f f1pos=%.4f auc=%.4f (thr=%.3f)" % (kd["accuracy"], kd["f1_pos"], kd["auc"], thr))
print("对照 bi12: acc=%.4f f1pos=%.4f auc=%.4f" % (base["acc"], base["f1pos"], base["auc"]))
for k in ("acc", "f1_pos", "auc"):
    print(f"  d{k}: {d[k]['mean']:+.4f} [{d[k]['lo']:+.4f},{d[k]['hi']:+.4f}]")
out = ROOT / "experiments/v5/runs/bi12-distill/metrics.json"
out.write_text(json.dumps({"student": {k: kd[k] for k in ("accuracy", "f1_weighted", "f1_pos", "auc", "threshold")},
                           "baseline_bi12": base, "paired_vs_bi12": {k: d[k] for k in ("acc", "f1_pos", "auc")},
                           "ckpt_epoch": ck.get("epoch")}, ensure_ascii=False, indent=2), encoding="utf-8")
print("->", out)
