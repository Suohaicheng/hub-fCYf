"""训练 BiEncoder / CrossEncoder（AFQMC）

用法示例：
  python src/train.py --arch bi    --backbone bert --layers 4 --train_size 10000 --epochs 3
  python src/train.py --arch cross --backbone rbt3 --train_size 10000 --epochs 3

产物：outputs/runs/<run_id>/{config.json, epoch_log.jsonl, metrics.json,
                            val_preds.csv, test_preds.csv, ckpt.pt, train.log}
"""
from __future__ import annotations
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import torch

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", str(
    Path(__file__).resolve().parents[1] / ".hfhome"))


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import dataio, metrics, models  # noqa: E402

BACKBONES = {
    "bert": "/Users/fvictory/Desktop/八斗学院/八斗精品班/第四周 语言模型/bert-base-chinese",
    "rbt3": str(ROOT / "models" / "hfl-rbt3"),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_enc(tok, arch, rows, max_len):
    s1 = [r["sentence1"] for r in rows]
    s2 = [r["sentence2"] for r in rows]
    if arch == "cross":
        enc = dataio.encode_pairs(tok, s1, s2, max_len)
        enc["labels"] = torch.tensor([r["label"] for r in rows])
        return enc
    a = tok(s1, truncation=True, max_length=max_len,
            padding="max_length", return_tensors="pt")
    b = tok(s2, truncation=True, max_length=max_len,
            padding="max_length", return_tensors="pt")
    enc = {}
    for k, v in a.items():
        enc[f"a_{k}"] = v
    for k, v in b.items():
        enc[f"b_{k}"] = v
    enc["labels"] = torch.tensor([r["label"] for r in rows])
    return enc


def split_batch(enc, idx, arch, model_type):
    if arch == "cross":
        batch = {k: v[idx].to("cpu") for k, v in enc.items() if k != "labels"}
        batch = dataio.move(batch, DEVICE, model_type)
        return batch, enc["labels"][idx].to(DEVICE)
    ba, bb = {}, {}
    for k, v in enc.items():
        if k == "labels":
            continue
        if k.startswith("a_"):
            ba[k[2:]] = v[idx]
        else:
            bb[k[2:]] = v[idx]
    return (dataio.move(ba, DEVICE, model_type), dataio.move(bb, DEVICE, model_type)), enc["labels"][idx].to(DEVICE)


@torch.no_grad()
def predict_probs(model, enc, arch, bs=128):
    model.eval()
    n = enc["labels"].shape[0]
    out = np.zeros(n, dtype=np.float32)
    mt = model.model_type
    for idx in dataio.batch_iter(n, bs, shuffle=False):
        idx = list(idx)
        if arch == "cross":
            batch = {k: v[idx] for k, v in enc.items() if k != "labels"}
            logits = model(**dataio.move(batch, DEVICE, mt))
            p = torch.softmax(logits.float(), dim=-1)[:, 1]
        else:
            ba, bb = split_batch_plain(enc, idx)
            ea, eb = model(dataio.move(ba, DEVICE, mt),
                           dataio.move(bb, DEVICE, mt))
            p = (1 + (ea * eb).sum(-1)) / 2  # cos∈[-1,1] → prob∈[0,1]，越相似越接近 1
        out[idx] = p.float().cpu().numpy()
    return out


def split_batch_plain(enc, idx):
    ba, bb = {}, {}
    for k, v in enc.items():
        if k == "labels":
            continue
        if k.startswith("a_"):
            ba[k[2:]] = v[idx]
        else:
            bb[k[2:]] = v[idx]
    return ba, bb

# 主函数


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["bi", "cross"], required=True)
    ap.add_argument("--backbone", default="bert", choices=list(BACKBONES))
    ap.add_argument("--layers", type=int, default=4, help="截断层数；0 表示用原始层数")
    ap.add_argument("--train_size", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=48)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--run_id", default=None)
    args = ap.parse_args()

    global DEVICE
    torch.set_num_threads(args.threads)
    DEVICE = "cpu"
    set_seed(args.seed)

    layers = args.layers or None
    bb_name = Path(BACKBONES[args.backbone]).name
    run_id = args.run_id or f"{args.arch}_{args.backbone}_{layers or 'full'}L_ts{args.train_size}_e{args.epochs}"
    out_dir = ROOT / "outputs" / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "train.log", "w", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    # ── 数据 ──────────────────────────────────────────────────────────────
    tr = dataio.load_jsonl(dataio.DATA_DIR / "train.jsonl")
    va = dataio.load_jsonl(dataio.DATA_DIR / "validation.jsonl")
    te = dataio.load_jsonl(dataio.DATA_DIR / "test.jsonl")
    tr_sub = dataio.stratified_subset(tr, args.train_size, seed=args.seed)
    log(f"run={run_id} arch={args.arch} backbone={bb_name} layers={layers}")
    log(f"train {len(tr)} → 子集 {len(tr_sub)} (正例 {sum(r['label'] for r in tr_sub)}) ; "
        f"val {len(va)} ; test {len(te)}")

    tok = AutoTokenizer.from_pretrained(BACKBONES[args.backbone])
    t0 = time.time()
    enc_tr = build_enc(tok, args.arch, tr_sub, args.max_len)
    enc_va = build_enc(tok, args.arch, va, args.max_len)
    enc_te = build_enc(tok, args.arch, te, args.max_len)
    y_va = np.array([r["label"] for r in va])
    log(f"tokenize 完成 {time.time()-t0:.1f}s")

    # ── 模型 ──────────────────────────────────────────────────────────────
    model = models.build(
        args.arch, BACKBONES[args.backbone], layers).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"参数量 {n_params/1e6:.1f}M")
    mt = model.model_type

    steps_per_epoch = (len(tr_sub) + args.bs - 1) // args.bs
    total_steps = steps_per_epoch * args.epochs
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(
        opt, int(total_steps * 0.1), total_steps)
    crit = nn.CrossEntropyLoss()

    cfg = {"run_id": run_id, "arch": args.arch, "backbone": bb_name, "backbone_path": BACKBONES[args.backbone],
           "layers": layers, "train_size": len(tr_sub), "epochs": args.epochs, "bs": args.bs,
           "lr": args.lr, "max_len": args.max_len, "seed": args.seed, "margin": args.margin,
           "device": DEVICE, "params_m": round(n_params / 1e6, 2), "threads": args.threads,
           "train_pos": sum(r["label"] for r in tr_sub), "data": "AFQMC"}
    json.dump(cfg, open(out_dir / "config.json", "w",
              encoding="utf-8"), ensure_ascii=False, indent=2)

    rng = random.Random(args.seed)
    epoch_logs, best = [], None
    t_train0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep0 = time.time()
        tot_loss, tot_n, tot_correct = 0.0, 0, 0
        for idx in dataio.batch_iter(len(tr_sub), args.bs, shuffle=True, rng=rng):
            idx = list(idx)
            batch, y = split_batch(enc_tr, idx, args.arch, mt)
            if args.arch == "cross":
                logits = model(**batch)
                loss = crit(logits, y)
                tot_correct += (logits.argmax(-1) == y).sum().item()
            else:
                ea, eb = model(*batch)
                target = y.float() * 2 - 1
                loss = F.cosine_embedding_loss(
                    ea, eb, target, margin=args.margin)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot_loss += loss.item() * len(idx)
            tot_n += len(idx)
        ep_train_t = time.time() - ep0

        # 每 epoch 验证（同一阈值口径）
        pv0 = time.time()
        probs_va = predict_probs(model, enc_va, args.arch)
        best_th, curve = metrics.threshold_sweep(y_va, probs_va)
        m_f1best = metrics.metrics_at(y_va, probs_va, best_th["threshold"])
        m_05 = metrics.metrics_at(y_va, probs_va, 0.5)
        ep_eval_t = time.time() - pv0

        rec = {
            "epoch": ep,
            "train_loss": tot_loss / max(tot_n, 1),
            "train_acc": (tot_correct / tot_n) if args.arch == "cross" else None,
            "epoch_train_s": round(ep_train_t, 1),
            "epoch_eval_s": round(ep_eval_t, 1),
            "val_at_best_threshold": m_f1best,
            "val_at_0.5": m_05,
            "best_threshold_this_epoch": best_th["threshold"],
            "threshold_curve": curve,
        }
        epoch_logs.append(rec)
        log(f"epoch {ep}/{args.epochs} loss={rec['train_loss']:.4f} "
            f"acc@bestT={m_f1best['accuracy']:.4f} F1w={m_f1best['f1_weighted']:.4f} "
            f"F1pos={m_f1best['f1_pos']:.4f} T={best_th['threshold']:.2f} "
            f"(acc@0.5={m_05['accuracy']:.4f} F1pos@0.5={m_05['f1_pos']:.4f}) "
            f"train {ep_train_t:.0f}s eval {ep_eval_t:.0f}s")

        with open(out_dir / "epoch_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if best is None or m_f1best["f1_weighted"] > best[1]:
            best = (ep, m_f1best["f1_weighted"], best_th["threshold"], {
                    k: v.clone() for k, v in model.state_dict().items()})
            torch.save({"state_dict": best[3], "epoch": ep, "threshold": best_th["threshold"],
                        "config": cfg}, out_dir / "ckpt.pt")
            log(f"  ↳ 新最优 epoch={ep} F1w={best[1]:.4f}")

    total_train_s = time.time() - t_train0
    model.load_state_dict(best[3])
    th = best[2]

    # ── 最终评估（最优 epoch）─────────────────────────────────────────────
    t_inf0 = time.time()
    probs_va = predict_probs(model, enc_va, args.arch)
    val_inf_s = time.time() - t_inf0
    t_inf0 = time.time()
    probs_te = predict_probs(model, enc_te, args.arch)
    test_inf_s = time.time() - t_inf0

    final_val = metrics.metrics_at(y_va, probs_va, th)
    _, curve = metrics.threshold_sweep(y_va, probs_va)
    final_val_05 = metrics.metrics_at(y_va, probs_va, 0.5)

    result = {
        "run_id": run_id, "config": cfg,
        "best_epoch": best[0], "threshold": th,
        "val": final_val, "val_at_0.5": final_val_05,
        "threshold_curve": curve,
        "time": {"total_train_s": round(total_train_s, 1),
                 "per_epoch_s": [e["epoch_train_s"] for e in epoch_logs],
                 "val_infer_s": round(val_inf_s, 1),
                 "test_infer_s": round(test_inf_s, 1),
                 "val_pairs_per_s": round(len(va) / val_inf_s, 1),
                 "test_pairs_per_s": round(len(te) / test_inf_s, 1)},
        "epochs": epoch_logs,
    }
    json.dump(result, open(out_dir / "metrics.json", "w",
              encoding="utf-8"), ensure_ascii=False, indent=2)

    with open(out_dir / "val_preds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence1", "sentence2", "label",
                   "prob", "pred_at_threshold"])
        for r, p in zip(va, probs_va):
            w.writerow([r["sentence1"], r["sentence2"],
                       r["label"], f"{p:.6f}", int(p >= th)])
    with open(out_dir / "test_preds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence1", "sentence2", "prob", "pred_at_threshold"])
        for r, p in zip(te, probs_te):
            w.writerow([r["sentence1"], r["sentence2"],
                       f"{p:.6f}", int(p >= th)])

    log(f"完成 best_epoch={best[0]} T={th} Acc={final_val['accuracy']:.4f} "
        f"F1w={final_val['f1_weighted']:.4f} F1pos={final_val['f1_pos']:.4f} "
        f"总训练 {total_train_s/60:.1f}min")


if __name__ == "__main__":
    main()
