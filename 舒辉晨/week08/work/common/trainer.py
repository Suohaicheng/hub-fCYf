# -*- coding: utf-8 -*-
"""通用训练循环：BiEncoder 与 CrossEncoder 共用同一套 epoch 流程。

两种范式在这里的差异只有两处：
  1. 前向：双塔返回两个向量，交互型返回 logits
  2. 损失：CosineEmbeddingLoss vs CrossEntropyLoss
其余（优化器、warmup、选点、日志、显存统计）完全一致，保证横向可比。
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from common.metrics import evaluate, metrics_only


def _train_epoch(arch, model, loader, optimizer, scheduler, device, epoch, epochs,
                 grad_clip, log_every, step_log, margin=0.3):
    model.train()
    total_loss, total_n = 0.0, 0
    pbar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False, disable=None)

    for step, batch in enumerate(pbar):
        optimizer.zero_grad(set_to_none=True)

        if arch == "biencoder":
            a = {k[2:]: batch[k].to(device) for k in batch if k.startswith("a_") and k != "a_label"}
            b = {k[2:]: batch[k].to(device) for k in batch if k.startswith("b_") and k != "b_label"}
            labels = batch["label"].to(device)
            emb_a, emb_b = model(a, b)
            target = labels.float() * 2 - 1          # 0/1 → -1/+1
            loss = F.cosine_embedding_loss(emb_a, emb_b, target, margin=margin)
            bs = labels.size(0)
        else:
            labels = batch["label"].to(device)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch.get("token_type_ids", torch.zeros_like(batch["input_ids"])).to(device),
            )
            loss = F.cross_entropy(logits, labels)
            bs = labels.size(0)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * bs
        total_n += bs
        pbar.set_postfix(loss=f"{total_loss / total_n:.4f}")

        if step_log is not None and (step % log_every == 0 or step == len(loader) - 1):
            step_log.append({
                "epoch": epoch,
                "step": step,
                "global_step": (epoch - 1) * len(loader) + step,
                "loss": round(loss.item(), 5),
                "lr": scheduler.get_last_lr()[0],
            })

    return total_loss / max(total_n, 1)


def fit(arch, model, train_loader, val_loader, *, device, epochs=3, lr=2e-5,
        head_lr_mult=5.0, weight_decay=0.01, warmup_ratio=0.1, grad_clip=1.0,
        log_every=50, param_groups=None, margin=0.3) -> dict:
    """
    跑完整训练，返回过程记录与最优权重。

    选点规则：按验证集 F1(weighted) 取最优 epoch；阈值同步存下。
    """
    if param_groups is None:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    steps, epoch_records = [], []
    best = {"epoch": 0, "f1_weighted": -1.0, "state": None, "val": None, "threshold": 0.5}
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = _train_epoch(arch, model, train_loader, optimizer, scheduler, device,
                                  epoch, epochs, grad_clip, log_every, steps, margin)
        val = evaluate(arch, model, val_loader, device)     # 验证集搜阈值
        seconds = round(time.time() - t0, 1)

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val": metrics_only(val),
            "seconds": seconds,
            "lr_end": scheduler.get_last_lr()[0],
        }
        if torch.cuda.is_available():
            rec["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        epoch_records.append(rec)

        print(f"  epoch {epoch}/{epochs} | loss {train_loss:.4f} | "
              f"val acc {val['accuracy']:.4f} F1w {val['f1_weighted']:.4f} "
              f"F1pos {val['f1_pos']:.4f} thr {val['threshold']:.2f} | {seconds}s")

        if val["f1_weighted"] > best["f1_weighted"]:
            best = {
                "epoch": epoch,
                "f1_weighted": val["f1_weighted"],
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "val": metrics_only(val),
                "threshold": val["threshold"],
            }

    model.load_state_dict(best["state"])
    result = {
        "epochs": epoch_records,
        "steps": steps,
        "best": {k: v for k, v in best.items() if k != "state"},
        "timing": {
            "train_s": round(time.time() - t_start, 1),
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "s_per_step": round((time.time() - t_start) / max(total_steps, 1), 4),
        },
    }
    return result
