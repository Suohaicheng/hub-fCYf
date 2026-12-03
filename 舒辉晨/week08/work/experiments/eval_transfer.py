# -*- coding: utf-8 -*-
"""跨数据集评测：在 A 上训练的模型，拿到 B 的验证集上测。

关注两件事：
  1. 域迁移后 F1 掉多少（模型学到的到底是语义，还是这个域的用词习惯）
  2. 沿用原阈值会误判成什么样（阈值随域漂移的实证）

产物：results/transfer__<run_id>.json
"""

import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from common.data import build_loader, load_split
from common.metrics import evaluate, metrics_only
from common.models import build_model, load_tokenizer
from common.utils import load_config, read_json, resolve, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    results_dir = resolve(cfg["paths"]["results"])
    ckpt_dir = resolve(cfg["paths"]["checkpoints"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    runs = sorted(p for p in results_dir.glob("*__*.json")
                  if not p.name.startswith("transfer__"))
    print(f"待做跨域评测的 run：{len(runs)} 个")
    tokenizers = {}

    for path in runs:
        run = read_json(path)
        run_id, arch = run["run_id"], run["arch"]
        src_ds = run["dataset"]
        out_path = results_dir / f"transfer__{run_id}.json"
        if out_path.exists() and not args.force:
            print(f"跳过 {run_id}（已有跨域结果）")
            continue

        ckpt_path = ckpt_dir / f"{run_id}.pt"
        if not ckpt_path.exists():
            print(f"跳过 {run_id}（缺 checkpoint）")
            continue

        model_key = run["model"]
        model_path = cfg["models"][model_key]["path"]
        if model_key not in tokenizers:
            tokenizers[model_key] = load_tokenizer(model_path)
        tok = tokenizers[model_key]

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        kwargs = {"dropout": ckpt.get("dropout", 0.1)}
        if arch == "biencoder":
            kwargs["pool"] = ckpt.get("pool", "mean")
        model = build_model(arch, model_path, ckpt["num_hidden_layers"], **kwargs).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        max_length = ckpt["max_length"]
        src_threshold = ckpt["threshold"]
        transfers = {}
        for other_ds in cfg["datasets"]:
            if other_ds == src_ds:
                continue
            rows = load_split(cfg, other_ds, "validation")
            loader = build_loader(rows, arch, tok, max_length,
                                  cfg["train"]["eval_batch_size"], shuffle=False)
            fixed = evaluate(arch, model, loader, device, threshold=src_threshold)
            tuned = evaluate(arch, model, loader, device, threshold=None)
            transfers[other_ds] = {
                "dataset_name": cfg["datasets"][other_ds]["name"],
                "fixed_threshold": metrics_only(fixed),
                "tuned_threshold": metrics_only(tuned),
                "delta_f1_weighted": round(tuned["f1_weighted"] - fixed["f1_weighted"], 4),
                "threshold_shift": round(tuned["threshold"] - src_threshold, 4),
            }
            print(f"{run_id:34} → {other_ds:6} "
                  f"固定阈值 F1w {fixed['f1_weighted']:.4f} / "
                  f"重搜阈值 F1w {tuned['f1_weighted']:.4f}")

        write_json({
            "run_id": run_id,
            "arch": arch,
            "model": model_key,
            "source_dataset": src_ds,
            "source_val_f1_weighted": run["fit"]["best"]["val"]["f1_weighted"],
            "source_threshold": src_threshold,
            "transfers": transfers,
        }, out_path)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("跨域评测完成")


if __name__ == "__main__":
    main()
