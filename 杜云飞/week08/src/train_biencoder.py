"""
BiEncoder 训练脚本（表示型文本匹配，Sentence-BERT 架构）

教学重点：
  1. CosineEmbeddingLoss — 直接优化余弦相似度：
       正例对 (label=1) → cosine_sim 趋向 +1
       负例对 (label=0) → cosine_sim 低于 margin（默认 0.3），超出才计入 loss
  2. TripletLoss — 约束三角关系：
       sim(anchor, positive) > sim(anchor, negative) + margin
       无需标签，只需正/负样本的相对关系
  3. 评估时的阈值搜索 — BiEncoder 输出连续相似度，需在 val 上搜最优分类阈值
  4. num_hidden_layers 限层 — 4 层约为全量的 1/3 时间，适合课堂快速演示

Loss 对比总结（供学生参考）：
  CosineEmbeddingLoss：
    - 直接用已有 (s1, s2, label) 对，无需额外构造
    - 负样本到一定距离后梯度归零（margin 起到边界作用）
  TripletLoss：
    - 需构造 (anchor, positive, negative) 三元组
    - 更明确地告诉模型"相对远近"关系，适合检索/排序场景
    - 负样本质量影响训练效果（随机 vs 难负样本）

使用方式：
  # CosineEmbeddingLoss（默认）
  python train_biencoder.py

  # TripletLoss
  python train_biencoder.py --loss triplet

  # 自定义参数
  python train_biencoder.py --loss cosine --pool mean --num_hidden_layers 4 --epochs 3

依赖：
  pip install torch transformers scikit-learn tqdm
"""

#region 0. 导入库与环境变量
import os
import random
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # 避免部分环境重复加载 OpenMP 库报错

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.optim import AdamW
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

from dataset import build_pair_loaders, build_triplet_loader
from evaluate import eval_biencoder
from model import build_biencoder
#endregion

#region 1. 默认路径
# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent  # 项目根目录：src 的上一级
DATA_DIR   = ROOT / "data" / "afqmc"  # AFQMC 数据目录
BERT_PATH  = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"  # 预训练 BERT 路径（长行豁免对齐）
OUTPUT_DIR = ROOT / "outputs"  # 输出根目录
CKPT_DIR   = OUTPUT_DIR / "checkpoints"  # checkpoint 保存目录
LOG_DIR    = OUTPUT_DIR / "logs"  # 训练日志目录
#endregion

#region 2. 训练循环
# ── 训练一个 epoch ────────────────────────────────────────────────────────

#region 2.1 函数：CosineEmbeddingLoss 训练一个 epoch   【函数:train_one_epoch_cosine(model,loader,optimizer,scheduler,device,epoch,total_epochs,margin,grad_accum),return 平均 loss】
def train_one_epoch_cosine(model, loader, optimizer, scheduler, device,
                           epoch, total_epochs, margin, grad_accum):
    """CosineEmbeddingLoss 训练 loop"""
    model.train()  # 切换训练模式
    total_loss, total_samples = 0.0, 0  # 累计 loss 与样本数
    optimizer.zero_grad()  # 清空上一轮梯度

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cosine]", leave=False)  # 进度条（长行豁免）
    for step, batch in enumerate(pbar):
        batch_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }  # batch_a：句子 A 的 BERT 输入字典，input_ids/attention_mask/token_type_ids 均为 (B,L)
        batch_b = {
            "input_ids":      batch["input_ids_b"].to(device),
            "attention_mask": batch["attention_mask_b"].to(device),
            "token_type_ids": batch["token_type_ids_b"].to(device),
        }  # batch_b：句子 B 的 BERT 输入字典，字段形状同 batch_a
        labels  = batch["label"].to(device)  # 标签 (B,)，1 表示正例对、0 表示负例对

        emb_a, emb_b = model(batch_a, batch_b)  # 编码 A/B：(B,H)，H 为句向量维度

        # label 0→-1，1→+1（cosine_embedding_loss 要求 target ∈ {-1, +1}）
        cos_target = (labels.float() * 2 - 1)  # 标签映射 (B,)：0→-1，1→+1
        loss = F.cosine_embedding_loss(emb_a, emb_b, cos_target, margin=margin)  # 余弦损失标量

        (loss / grad_accum).backward()  # 梯度累积：loss 除以 grad_accum 后反传
        if (step + 1) % grad_accum == 0:  # 达到累积步数才更新参数
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪，max_norm=1.0
            optimizer.step()  # 更新参数
            scheduler.step()  # 更新学习率
            optimizer.zero_grad()  # 清空梯度

        total_loss    += loss.item() * labels.size(0)  # 按样本数加权累计 loss
        total_samples += labels.size(0)  # 累计样本数
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")  # 进度条显示累计平均 loss（长行豁免）

    return total_loss / total_samples  # 返回本 epoch 平均 loss
#endregion

#region 2.2 函数：TripletLoss 训练一个 epoch   【函数:train_one_epoch_triplet(model,loader,optimizer,scheduler,device,epoch,total_epochs,margin,grad_accum),return 平均 loss】
def train_one_epoch_triplet(model, loader, optimizer, scheduler, device,
                            epoch, total_epochs, margin, grad_accum):
    """TripletLoss 训练 loop"""
    model.train()  # 切换训练模式
    total_loss, total_samples = 0.0, 0  # 累计 loss 与样本数
    optimizer.zero_grad()  # 清空上一轮梯度

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Triplet]", leave=False)  # 进度条（长行豁免）
    for step, batch in enumerate(pbar):
        enc_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }  # enc_a：anchor 的 BERT 输入字典，字段形状 (B,L)
        enc_p = {
            "input_ids":      batch["input_ids_p"].to(device),
            "attention_mask": batch["attention_mask_p"].to(device),
            "token_type_ids": batch["token_type_ids_p"].to(device),
        }  # enc_p：positive 的 BERT 输入字典，字段形状 (B,L)
        enc_n = {
            "input_ids":      batch["input_ids_n"].to(device),
            "attention_mask": batch["attention_mask_n"].to(device),
            "token_type_ids": batch["token_type_ids_n"].to(device),
        }  # enc_n：negative 的 BERT 输入字典，字段形状 (B,L)

        emb_a = model.encode(**enc_a)  # anchor 句向量：(B,H)
        emb_p = model.encode(**enc_p)  # positive 句向量：(B,H)
        emb_n = model.encode(**enc_n)  # negative 句向量：(B,H)

        # triplet_margin_loss 默认用欧氏距离；
        # 由于 encode() 已 L2 归一化，向量在单位球上，欧氏距离与余弦距离单调相关
        loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=margin)  # 三元组损失标量

        (loss / grad_accum).backward()  # 梯度累积：loss 除以 grad_accum 后反传
        if (step + 1) % grad_accum == 0:  # 达到累积步数才更新参数
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪，max_norm=1.0
            optimizer.step()  # 更新参数
            scheduler.step()  # 更新学习率
            optimizer.zero_grad()  # 清空梯度

        bs = emb_a.size(0)  # 当前 batch 大小
        total_loss    += loss.item() * bs  # 按样本数加权累计 loss
        total_samples += bs  # 累计样本数
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")  # 进度条显示累计平均 loss（长行豁免）

    return total_loss / total_samples  # 返回本 epoch 平均 loss
#endregion
#endregion

#region 3. 主训练流程
# ── 主训练流程 ────────────────────────────────────────────────────────────

#region 3.1 函数：主训练入口   【函数:main(),return None】
def main():
    """主训练流程：解析参数、构建数据/模型、逐 epoch 训练并保存最优 checkpoint。"""
    args = parse_args()  # 解析命令行参数

    # 固定随机种子：没有它，同一配置重跑会有 0.5~0.8 个点的波动，
    # 消融表里的「差值」就分不清是变量造成的还是随机性造成的。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 产物隔离：指定 --outdir 时把 ckpt/ 与日志改到该目录下，
    # 不指定则完全保持原来的 outputs/ 行为（向后兼容）。
    if args.outdir:
        global OUTPUT_DIR, CKPT_DIR, LOG_DIR
        OUTPUT_DIR = Path(args.outdir).resolve()
        CKPT_DIR = OUTPUT_DIR / "ckpt"
        LOG_DIR = OUTPUT_DIR

    CKPT_DIR.mkdir(parents=True, exist_ok=True)  # 创建 checkpoint 目录
    LOG_DIR.mkdir(parents=True, exist_ok=True)  # 创建日志目录

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 选择 GPU/CPU
    print(f"设备: {device}")
    print(f"Loss 类型: {args.loss}  池化策略: {args.pool}  "
          f"BERT 层数: {args.num_hidden_layers}  Epochs: {args.epochs}")

    # ── Tokenizer & DataLoader ────────────────────────────────────────────
    #region 3.1.1 Tokenizer 与 DataLoader
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)  # 加载中文 BERT Tokenizer
    print("\nDataLoader 构建中...")

    if args.loss == "cosine":
        train_loader, val_loader, _ = build_pair_loaders(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
        )  # 成对数据：返回 train/val 以及测试 loader（此处测试集暂不使用）
    else:  # triplet
        train_loader, val_loader = build_triplet_loader(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
        )  # 三元组数据：返回 train/val loader
    #endregion

    # ── 模型 ─────────────────────────────────────────────────────────────
    #region 3.1.2 构建模型
    print("\n构建模型...")
    model = build_biencoder(
        bert_path=args.bert_path,
        pool=args.pool,
        num_hidden_layers=args.num_hidden_layers,
    ).to(device)  # 构建 BiEncoder 并放到设备上
    #endregion

    # ── 分层学习率 ────────────────────────────────────────────────────────
    #region 3.1.3 优化器与学习率调度
    # BERT 骨干用较小 lr，防止预训练知识被过度破坏
    bert_params = list(model.bert.parameters())  # BERT 骨干参数
    head_params = list(model.dropout.parameters())  # dropout 头参数

    optimizer = AdamW([
        {"params": bert_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=0.01)  # 分组学习率：BERT 用 args.lr，head 用倍数放大

    total_steps  = len(train_loader) * args.epochs // args.grad_accum  # 总优化步数
    warmup_steps = int(total_steps * args.warmup_ratio)  # warmup 步数
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )  # 线性 warmup + 线性衰减调度器
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")
    #endregion

    # ── 训练循环 ──────────────────────────────────────────────────────────
    #region 3.1.4 逐 epoch 训练与验证
    ckpt_name = f"biencoder_{args.loss}_best.pt"  # 最优 checkpoint 文件名
    ckpt_path = CKPT_DIR / ckpt_name  # 最优 checkpoint 完整路径
    best_val_f1 = 0.0  # 记录最优 val F1
    log_records = []  # 记录每个 epoch 的日志字典

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()  # 记录 epoch 开始时间

        if args.loss == "cosine":
            train_loss = train_one_epoch_cosine(
                model, train_loader, optimizer, scheduler, device,
                epoch, args.epochs, args.margin, args.grad_accum,
            )  # CosineEmbeddingLoss 训练一个 epoch
        else:
            train_loss = train_one_epoch_triplet(
                model, train_loader, optimizer, scheduler, device,
                epoch, args.epochs, args.margin, args.grad_accum,
            )  # TripletLoss 训练一个 epoch

        # 每个 epoch 末评估 val（BiEncoder：相似度 + 阈值搜索）
        val_metrics = eval_biencoder(model, val_loader, device)  # 返回 dict：accuracy/f1/threshold
        elapsed = time.time() - t0  # 本 epoch 耗时（秒）

        val_acc = val_metrics["accuracy"]  # 验证集准确率
        val_f1  = val_metrics["f1"]  # 验证集 F1
        val_thr = val_metrics["threshold"]  # 验证集最优分类阈值
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} threshold={val_thr:.2f} | "
              f"{elapsed:.0f}s")

        log_records.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_acc": val_acc, "val_f1": val_f1,
            "threshold": val_thr, "elapsed_s": elapsed,
        })  # 追加本 epoch 日志记录

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1  # 更新最优 val F1
            torch.save({
                "epoch":      epoch,
                "state_dict": model.state_dict(),
                "threshold":  val_thr,
                "val_acc":    val_acc,
                "val_f1":     val_f1,
                "args":       vars(args),
            }, ckpt_path)  # 保存当前最优模型与阈值
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1={val_f1:.4f})")
    #endregion

    # ── 训练完成，保存日志 ────────────────────────────────────────────────
    #region 3.1.5 保存训练日志
    log_path = LOG_DIR / f"biencoder_{args.loss}_log.json"  # 日志 JSON 路径
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_records, f, ensure_ascii=False, indent=2)  # 写入每个 epoch 的指标
    print(f"\n训练完成。最优 val_f1={best_val_f1:.4f}")
    print(f"训练日志 → {log_path}")
    print(f"最优 checkpoint → {ckpt_path}")
    print(f"\n运行评估：python evaluate.py --model_type biencoder --ckpt {ckpt_path}")
    #endregion
#endregion
#endregion

#region 4. 参数解析
# ── 参数解析 ──────────────────────────────────────────────────────────────

#region 4.1 函数：解析命令行参数   【函数:parse_args(),return argparse.Namespace】
def parse_args():
    """解析命令行参数并返回 argparse.Namespace。"""
    parser = argparse.ArgumentParser(description="BiEncoder 训练（表示型文本匹配）")  # 创建参数解析器
    parser.add_argument("--bert_path",         default=str(BERT_PATH),   type=str)
    parser.add_argument("--data_dir",          default=str(DATA_DIR),    type=str)
    parser.add_argument("--loss",              default="cosine",
                        choices=["cosine", "triplet"],
                        help="训练损失类型：cosine（CosineEmbeddingLoss）或 triplet（TripletLoss）")
    parser.add_argument("--pool",              default="mean",
                        choices=["cls", "mean", "max"],
                        help="句向量池化策略（Sentence-BERT 论文推荐 mean）")
    parser.add_argument("--num_hidden_layers", default=4,    type=int,
                        help="BERT Transformer 层数（默认 4 层快速验证；全量 12 层留给学生）")
    parser.add_argument("--epochs",            default=3,    type=int)
    parser.add_argument("--batch_size",        default=32,   type=int)
    parser.add_argument("--max_length",        default=64,   type=int,  help="单句最大 token 数")
    parser.add_argument("--lr",                default=2e-5, type=float, help="BERT 层学习率")
    parser.add_argument("--head_lr_mult",      default=5.0,  type=float, help="dropout 层学习率倍数")
    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
    parser.add_argument("--grad_accum",        default=1,    type=int)
    parser.add_argument("--margin",            default=0.3,  type=float,
                        help="CosineEmbeddingLoss 的 margin；TripletLoss 的 margin 同参数")
    parser.add_argument("--outdir",            default="",   type=str,
                        help="产物根目录（默认项目 outputs/）。跑批量实验时每条传独立目录，"
                             "checkpoint 与训练日志都写进去，避免多组实验互相覆盖")
    parser.add_argument("--seed",              default=42,   type=int,
                        help="随机种子。同一配置重复跑必须一致，否则消融的差值分不清是变量还是随机波动")
    return parser.parse_args()  # 返回解析后的参数对象
#endregion
#endregion

#region 5. 程序入口
if __name__ == "__main__":
    main()  # 执行主训练流程
#endregion
