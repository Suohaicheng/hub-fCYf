"""E2：蒸馏（CrossEncoder 老师 -> Bi-12L 学生）。

动机：CE 的排序能力更强（AUC 0.705+），但 O(N) 不能预计算；双塔 O(1) 但弱一点。
蒸馏把老师的"软分数"灌给学生，通常能在保持 O(1) 的前提下拿到老师的部分收益。
损失：cosine_embedding_loss(硬标签) + λ · MSE((cos+1)/2, 老师概率)
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
sys.path.insert(0, str(ROOT / "src"))
from lib_v3 import PairRows, find_threshold, load_jsonl, load_biencoder, metrics_at, score_pairs
from model import build_biencoder
from evaluate import eval_biencoder
from analyze_rounds import paired_delta

BERT = "D:/AI_learn/Model/bert-base-chinese"


class TeacherPairRows(PairRows):
    """带上老师分数的句对数据集（shuffle 时也能按样本对齐）。"""

    def __init__(self, rows, tok, teacher, max_length=64):
        super().__init__(rows, tok, max_length)
        self.teacher = teacher

    def __getitem__(self, i):
        d = super().__getitem__(i)
        d["teacher"] = torch.tensor(float(self.teacher[i]), dtype=torch.float32)
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_npz", default=str(ROOT / "experiments/v5/runs/stack-e1/scores.npz"))
    ap.add_argument("--outdir", default=str(ROOT / "experiments/v5/runs/bi12-distill"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.outdir); (out / "ckpt").mkdir(parents=True, exist_ok=True)
    z = np.load(args.teacher_npz)
    teacher = z["Xtr"][:, 2].astype("float32")          # CE 在 train 上的概率
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tok = BertTokenizer.from_pretrained(BERT)
    train_rows = load_jsonl(ROOT / "data/afqmc/train.jsonl")
    val_rows = load_jsonl(ROOT / "data/afqmc/validation.jsonl")
    train_ds = TeacherPairRows(train_rows, tok, teacher, 64)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(PairRows(val_rows, tok, 64), batch_size=64, shuffle=False, num_workers=0)

    model = build_biencoder(BERT, pool="mean", num_hidden_layers=12).to(dev)
    opt = AdamW([{"params": model.bert.parameters(), "lr": args.lr}], weight_decay=0.01)
    steps = len(train_loader) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)



    best_auc, log = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train(); tot, n = 0.0, 0
        for step, b in enumerate(tqdm(train_loader, desc=f"ep{ep}", leave=False)):
            ea = model.encode(b["input_ids_a"].to(dev), b["attention_mask_a"].to(dev), b["token_type_ids_a"].to(dev))
            eb = model.encode(b["input_ids_b"].to(dev), b["attention_mask_b"].to(dev), b["token_type_ids_b"].to(dev))
            cos = (ea * eb).sum(-1)
            cos_target = b["label"].to(dev).float() * 2 - 1
            loss_hard = F.cosine_embedding_loss(ea, eb, cos_target, margin=0.3)
            loss_kd = F.mse_loss((cos + 1) / 2, b["teacher"].to(dev))
            loss = loss_hard + args.lam * loss_kd
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item() * len(cos); n += len(cos)
        vm = eval_biencoder(model, val_loader, dev)
        row = {"epoch": ep, "train_loss": tot / max(n, 1), "val_acc": vm["accuracy"],
               "val_f1": vm["f1"], "val_auc": vm["auc"], "threshold": vm["threshold"]}
        log.append(row)
        print(f"ep{ep} loss={row['train_loss']:.4f} val_acc={vm['accuracy']:.4f} f1={vm['f1']:.4f} auc={vm['auc']:.4f}")
        if vm["auc"] > best_auc:
            best_auc = vm["auc"]
            torch.save({"epoch": ep, "state_dict": model.state_dict(), "threshold": vm["threshold"],
                        "val_acc": vm["accuracy"], "val_f1": vm["f1"], "args": vars(args)},
                       out / "ckpt" / "biencoder_triplet_best.pt")

    (out / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    # 与两个对照比：纯 12L、纯 CE
    m, _ = load_biencoder(out / "ckpt" / "biencoder_triplet_best.pt", BERT)
    sims, y = score_pairs(m, val_rows, tok, dev)
    thr, _ = find_threshold(y, sims)
    kd = metrics_at(y, sims, thr)
    base = json.loads((ROOT / "experiments/v5/runs/stack-e1/fusion_clean.json").read_text(encoding="utf-8"))["singles"]["bi12"]
    d = paired_delta(y, z["Xva"][:, 0], base["thr"], sims, thr)
    print(f"\n蒸馏学生: acc={kd['accuracy']:.4f} f1pos={kd['f1_pos']:.4f} auc={kd['auc']:.4f}")
    print(f"对照 bi12: acc={base['acc']:.4f} f1pos={base['f1pos']:.4f} auc={base['auc']:.4f}")
    for k in ("acc", "f1_pos", "auc"):
        print(f"  d{k}: {d[k]['mean']:+.4f} [{d[k]['lo']:+.4f},{d[k]['hi']:+.4f}]")
    (out / "metrics.json").write_text(json.dumps(
        {"student": {kk: kd[kk] for kk in ("accuracy", "f1_weighted", "f1_pos", "auc", "threshold")},
         "baseline_bi12": base, "paired_vs_bi12": {k: d[k] for k in ("acc", "f1_pos", "auc")},
         "lam": args.lam, "epochs": args.epochs}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
