# -*- coding: utf-8 -*-
"""单次训练入口：一个 (数据集, 范式, 基模) 组合跑一次完整训练 + 评测。

示例：
  python train.py --dataset lcqmc --arch biencoder --model bert-base
  python train.py --dataset bq --arch crossencoder --model macbert --epochs 2
  python train.py --dataset lcqmc --arch biencoder --model rbt3 --limit 4000 --epochs 1  # 快速验证

产物：
  results/<run_id>.json                    过程指标 + 测试集结果
  outputs/checkpoints/<run_id>.pt          最优权重 + 阈值 + 结构参数
  outputs/logs/<run_id>.log                完整控制台输出
"""

import argparse
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

from common.data import build_loader, build_loaders, load_split
from common.metrics import evaluate, metrics_only
from common.models import build_model, count_params_m, load_tokenizer, split_param_groups
from common.trainer import fit
from common.utils import (ensure_dir, env_info, load_config, resolve, restore_stdout,
                          stamp, tee_stdout, write_json)


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description="文本匹配单次训练")
    p.add_argument("--dataset", default="lcqmc", choices=list(cfg["datasets"]),
                   help="数据集：lcqmc（通用域）/ bq（银行域）")
    p.add_argument("--arch", default="biencoder", choices=["biencoder", "crossencoder"])
    p.add_argument("--model", default="bert-base", choices=list(cfg["models"]),
                   help="基模：bert-base / macbert / rbt3")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--layers", type=int, default=None, help="覆盖基模的 Transformer 层数")
    p.add_argument("--limit", type=int, default=None, help="训练集只用前 N 条（快速实验）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="", help="结果文件名后缀，避免覆盖")
    p.add_argument("--skip-test", action="store_true", help="不跑测试集（矩阵试跑时用）")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    tcfg = cfg["train"]
    arch_cfg = cfg["archs"][args.arch]
    model_cfg = cfg["models"][args.model]
    ds_cfg = cfg["datasets"][args.dataset]

    seed = args.seed if args.seed is not None else tcfg["seed"]
    epochs = args.epochs if args.epochs is not None else tcfg["epochs"]
    batch_size = args.batch_size or tcfg["batch_size"]
    lr = args.lr or tcfg["lr"]
    max_length = args.max_length or arch_cfg["max_length"]
    layers = args.layers if args.layers is not None else model_cfg["num_hidden_layers"]

    run_id = f"{args.dataset}__{args.arch}__{args.model}"
    if args.limit:
        run_id += f"__n{args.limit}"
    if args.tag:
        run_id += f"__{args.tag}"

    log_path = ensure_dir(resolve(cfg["paths"]["logs"])) / f"{run_id}.log"
    original_stdout = tee_stdout(log_path)

    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("=" * 78)
        print(f"运行 {run_id}   [{stamp()}]")
        print("=" * 78)
        print(f"数据集 : {ds_cfg['name']}（{ds_cfg['domain']}）")
        print(f"范式   : {args.arch}   基模: {model_cfg['display']}（{layers} 层）")
        print(f"超参   : epochs={epochs} batch={batch_size} lr={lr} max_len={max_length} seed={seed}")
        print(f"设备   : {device}")

        tokenizer = load_tokenizer(model_cfg["path"])
        train_loader, val_loader, train_rows, val_rows = build_loaders(
            cfg, args.dataset, args.arch, tokenizer,
            batch_size=batch_size, max_length=max_length,
            train_limit=args.limit, seed=seed,
        )
        print(f"数据   : train {len(train_rows):,} / val {len(val_rows):,} "
              f"（{len(train_loader)} / {len(val_loader)} batch）")

        kwargs = {"dropout": arch_cfg["dropout"]}
        if args.arch == "biencoder":
            kwargs["pool"] = arch_cfg["pool"]
        model = build_model(args.arch, model_cfg["path"], layers, **kwargs).to(device)
        params_m = count_params_m(model)
        print(f"模型   : 参数量 {params_m}M")

        param_groups = split_param_groups(model, lr, tcfg["head_lr_mult"])
        print(f"参数组 : {[(g['name'], len(g['params']), g['lr']) for g in param_groups]}")

        fit_res = fit(
            args.arch, model, train_loader, val_loader,
            device=device, epochs=epochs, lr=lr,
            head_lr_mult=tcfg["head_lr_mult"], weight_decay=tcfg["weight_decay"],
            warmup_ratio=tcfg["warmup_ratio"], grad_clip=tcfg["grad_clip"],
            log_every=tcfg["log_every"], param_groups=param_groups,
            margin=arch_cfg.get("margin", 0.3),
        )

        ckpt_dir = ensure_dir(resolve(cfg["paths"]["checkpoints"]))
        ckpt_path = ckpt_dir / f"{run_id}.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "arch": args.arch,
            "model": args.model,
            "num_hidden_layers": layers,
            "max_length": max_length,
            "pool": arch_cfg.get("pool", "mean"),
            "dropout": arch_cfg["dropout"],
            "threshold": fit_res["best"]["threshold"],
            "run_id": run_id,
            "dataset": args.dataset,
        }, ckpt_path)

        test_result = None
        if not args.skip_test:
            test_rows = load_split(cfg, args.dataset, "test")
            test_loader = build_loader(test_rows, args.arch, tokenizer, max_length,
                                       batch_size * 4, shuffle=False)
            test_result = evaluate(args.arch, model, test_loader, device,
                                   threshold=fit_res["best"]["threshold"])
            print(f"测试集 : acc {test_result['accuracy']:.4f} "
                  f"F1w {test_result['f1_weighted']:.4f} "
                  f"F1pos {test_result['f1_pos']:.4f} "
                  f"(阈值 {test_result['threshold']:.2f} 沿用验证集)")

        result = {
            "run_id": run_id,
            "dataset": args.dataset,
            "dataset_name": ds_cfg["name"],
            "domain": ds_cfg["domain"],
            "arch": args.arch,
            "model": args.model,
            "model_display": model_cfg["display"],
            "params_m": params_m,
            "config": {
                "epochs": epochs, "batch_size": batch_size, "lr": lr,
                "max_length": max_length, "num_hidden_layers": layers,
                "pool": arch_cfg.get("pool"), "seed": seed,
                "train_limit": args.limit,
            },
            "data": {"train": len(train_rows), "val": len(val_rows),
                     "test": None if test_result is None else test_result["n"]},
            "env": env_info(),
            "fit": fit_res,
            "test": None if test_result is None else metrics_only(test_result),
            "paths": {"ckpt": str(ckpt_path), "log": str(log_path)},
            "finished_at": stamp(),
        }
        result_path = ensure_dir(resolve(cfg["paths"]["results"])) / f"{run_id}.json"
        write_json(result, result_path)

        print(f"\n最优 epoch {fit_res['best']['epoch']} | "
              f"val F1w {fit_res['best']['f1_weighted']:.4f} | "
              f"阈值 {fit_res['best']['threshold']:.2f} | "
              f"训练 {fit_res['timing']['train_s']}s")
        print(f"结果 → {result_path}")
        print(f"权重 → {ckpt_path}")
    finally:
        restore_stdout(original_stdout)


if __name__ == "__main__":
    main()
