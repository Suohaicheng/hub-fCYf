"""
统一评估：一个 checkpoint × 四个数据集，两种阈值口径

四组数据：
  lcqmc/validation   训练域 val（模型选择用的那一份）
  lcqmc/test         训练域 test（12,500 对，最终报数）
  bq/validation      域外 · 银行客服（8,620 对）
  afqmc/validation   域外 · 金融（4,316 对，31% 正例）

两种阈值口径（回答「阈值会不会漂」）：
  frozen        用训练时在 LCQMC val 上标定的阈值，直接搬到别的域/测试集
  recalibrated  在目标集上重新搜阈值（上限参考，不是线上可用的口径）
Bi 用余弦相似度阈值；Cross 用 argmax（=0.5），recalibrated 时对 P(相似) 重新搜阈值。

用法：
  python evaluate.py --ckpt outputs/checkpoints/bi_bert_cosine_best.pt
  python evaluate.py --all                      # 评测 outputs/checkpoints 下全部
  python evaluate.py --all --limit 500          # 冒烟测试

产物：outputs/results/<run>.json（含每个数据集的指标、阈值曲线、逐对分数）
"""

import argparse
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import Subset
from transformers import BertTokenizer

from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data import DATASETS, build_eval_loader
from common.log import get_device, human_time
from common.metrics import (binary_metrics, find_best_threshold, score_biencoder,
                            score_crossencoder)
from common.model import CrossEncoder, BiEncoder
from common.paths import CKPT_DIR, RESULT_DIR, resolve_model

EVAL_TARGETS = [
    ("lcqmc", "validation"),
    ("lcqmc", "test"),
    ("bq", "validation"),
    ("afqmc", "validation"),
]


def parse_args():
    ap = argparse.ArgumentParser(description="统一评估：Bi/Cross × 多数据集")
    ap.add_argument("--ckpt", default=None, help="单个 checkpoint 路径")
    ap.add_argument("--all", action="store_true", help="评测 outputs/checkpoints 下全部 checkpoint")
    ap.add_argument("--limit", default=0, type=int, help="每个数据集只用 N 条（冒烟测试）")
    ap.add_argument("--batch_size", default=64, type=int)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model_dir = cfg.get("model_dir") or str(resolve_model(cfg["base_model_alias"]))

    if ckpt["model_type"] == "biencoder":
        model = BiEncoder(model_dir, pool=cfg.get("pool", "mean"),
                          num_hidden_layers=cfg["layers"])
        max_length = cfg.get("max_length", 64)
        mode = "pair"
    else:
        model = CrossEncoder(model_dir, num_hidden_layers=cfg["layers"])
        max_length = cfg.get("max_length", 128)
        mode = "cross"

    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    return model, tokenizer, ckpt, mode, max_length


def evaluate_ckpt(ckpt_path, device, limit=0, batch_size=64):
    model, tokenizer, ckpt, mode, max_length = load_model(ckpt_path, device)
    cfg = ckpt["config"]
    ckpt_thr = float(ckpt.get("threshold", 0.5))
    run = cfg.get("run") or ckpt_path.stem

    print(f"\n=== {run}  ({ckpt['model_type']}, {cfg.get('base_model')}, "
          f"{cfg.get('layers')} 层) 阈值={ckpt_thr:.3f} ===")
    results = {"run": run, "model_type": ckpt["model_type"],
               "base_model": cfg.get("base_model"), "base_model_alias": cfg.get("base_model_alias"),
               "layers": cfg.get("layers"), "loss": cfg.get("loss"),
               "pool": cfg.get("pool"), "checkpoint": str(ckpt_path),
               "ckpt_threshold": ckpt_thr, "datasets": {}}

    for dataset, split in EVAL_TARGETS:
        t0 = time.time()
        loader, rows = build_eval_loader(tokenizer, dataset, split, max_length,
                                         batch_size, mode=mode)
        if limit:
            # 前 N 条做冒烟测试（Subset 保序，rows 同步截断）
            idx = list(range(min(limit, len(rows))))
            loader = torch.utils.data.DataLoader(
                Subset(loader.dataset, idx), batch_size=batch_size,
                collate_fn=loader.collate_fn)
            rows = rows[:limit]

        labels = [r["label"] for r in rows]
        if mode == "pair":
            scores, _ = score_biencoder(model, loader, device)
        else:
            scores, _ = score_crossencoder(model, loader, device)

        # frozen：直接沿用训练时阈值
        frozen_pred = (np.asarray(scores) >= ckpt_thr).astype(int)
        frozen = binary_metrics(labels, frozen_pred, scores=scores)
        frozen["threshold"] = ckpt_thr
        frozen["n"] = len(labels)
        frozen["pos_ratio"] = round(float(np.mean(labels)), 4)

        # recalibrated：在目标集上重新搜阈值（上限参考）
        best_thr, best_f1, curve = find_best_threshold(scores, labels)
        recal_pred = (np.asarray(scores) >= best_thr).astype(int)
        recal = binary_metrics(labels, recal_pred, scores=scores)
        recal["threshold"] = round(float(best_thr), 4)
        recal["n"] = len(labels)
        recal["pos_ratio"] = round(float(np.mean(labels)), 4)

        key = f"{dataset}_{split}"
        results["datasets"][key] = {
            "dataset": dataset, "split": split,
            "label": DATASETS[dataset]["label"], "domain": DATASETS[dataset]["domain"],
            "frozen": frozen, "recalibrated": recal,
            "threshold_curve": curve,
            "scores": [round(float(x), 6) for x in scores],
            "labels": labels,
        }
        print(f"  {key:18s} n={len(labels):>6,} pos={frozen['pos_ratio']:.2f} | "
              f"frozen: acc={frozen['accuracy']:.4f} f1(w)={frozen['f1_weighted']:.4f} "
              f"f1+={frozen['f1_pos']:.4f} | recal thr={best_thr:.3f} "
              f"acc={recal['accuracy']:.4f} f1(w)={recal['f1_weighted']:.4f} "
              f"f1+={recal['f1_pos']:.4f} | {human_time(time.time() - t0)}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"{run}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  → {out}")
    return results


def main():
    args = parse_args()
    device = get_device(args.device)
    if args.all:
        paths = sorted(CKPT_DIR.glob("*_best.pt"))
        if not paths:
            raise SystemExit(f"{CKPT_DIR} 下没有 checkpoint，先跑训练")
    else:
        if not args.ckpt:
            raise SystemExit("请给 --ckpt，或使用 --all")
        paths = [Path(args.ckpt)]

    for p in paths:
        evaluate_ckpt(p, device, limit=args.limit, batch_size=args.batch_size)
    print(f"\n共评测 {len(paths)} 个 checkpoint，结果在 {RESULT_DIR}")


if __name__ == "__main__":
    main()
