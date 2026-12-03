#region 0. 模块说明
"""
CrossEncoder 训练脚本（交互型文本匹配）

教学重点：
  1. CrossEncoder vs BiEncoder 的关键差异：
       CrossEncoder 让两句在 BERT 每一层都充分交互（Self-Attention 跨句），
       表达能力更强但无法预计算，不适合向量检索；
       BiEncoder 两句独立编码，可预计算向量，适合大规模检索（如 RAG Recall）
  2. 输入格式：[CLS] s1 [SEP] s2 [SEP]，token_type_ids 区分两段
       这是 BERT 原始预训练任务（NSP，Next Sentence Prediction）的格式
  3. CrossEncoder 评估与普通分类完全相同，无需阈值搜索（argmax 即为预测）

使用方式：
  # 默认参数（4 层 BERT，3 epoch）
  python train_crossencoder.py

  # 自定义参数
  python train_crossencoder.py --num_hidden_layers 6 --epochs 5 --batch_size 16

依赖：
  pip install torch transformers scikit-learn tqdm
"""
#endregion

#region 1. 导入库与兼容设置
import os
import random
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # 兼容部分环境 OpenMP 重复加载报错

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

from dataset import build_crossencoder_loaders
from evaluate import eval_crossencoder
from model import build_crossencoder
#endregion

#region 2. 默认路径
# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent                                      # 项目根目录
DATA_DIR   = ROOT / "data" / "afqmc"                                           # AFQMC 数据目录
BERT_PATH  = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"      # 预训练 BERT 路径
OUTPUT_DIR = ROOT / "outputs"                                                  # 输出根目录
CKPT_DIR   = OUTPUT_DIR / "checkpoints"                                        # checkpoint 保存目录
LOG_DIR    = OUTPUT_DIR / "logs"                                               # 训练日志保存目录
#endregion


#region 3. 训练一个 epoch   【函数:train_one_epoch(model, loader, optimizer, scheduler, criterion, device, epoch, total_epochs, grad_accum),return (平均 loss, 平均 acc)】
# ── 训练一个 epoch ────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, epoch, total_epochs, grad_accum):
    """训练一个 epoch：前向、反向、梯度累积、更新，返回 (平均 loss, 平均 acc)。"""
    model.train()                                           # 切换训练模式（启用 Dropout 等）
    total_loss, total_correct, total_samples = 0.0, 0, 0    # 累计 loss、正确数、样本数
    optimizer.zero_grad()                                   # 清空上一轮梯度

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [CrossEncoder]", leave=False)  # 进度条
    for step, batch in enumerate(pbar):
        input_ids      = batch["input_ids"].to(device)          # 输入 token id 批张量，移到 device
        attention_mask = batch["attention_mask"].to(device)     # 注意力 mask，1 有效 / 0 padding
        token_type_ids = batch["token_type_ids"].to(device)     # 段 id，区分 s1 / s2
        labels         = batch["label"].to(device)              # 标签批张量

        logits = model(input_ids, attention_mask, token_type_ids)   # 前向：输出分类 logits
        loss   = criterion(logits, labels)                          # CrossEntropyLoss

        (loss / grad_accum).backward()                          # 梯度累积：损失先除以累积步数
        if (step + 1) % grad_accum == 0:                        # 达到累积步数才更新参数
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪，max_norm=1.0
            optimizer.step()                                    # 更新参数
            scheduler.step()                                    # 更新学习率
            optimizer.zero_grad()                               # 清空梯度

        preds = logits.argmax(dim=-1)                           # argmax 得到预测类别
        total_loss    += loss.item() * labels.size(0)           # 按样本数加权累计 loss
        total_correct += (preds == labels).sum().item()         # 累计预测正确数
        total_samples += labels.size(0)                         # 累计样本数
        pbar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",           # 当前累计平均 loss
            acc=f"{total_correct / total_samples:.4f}",         # 当前累计准确率
        )

    return total_loss / total_samples, total_correct / total_samples  # 返回 (平均 loss, 平均 acc)
#endregion


#region 4. 主训练流程   【函数:main()】
# ── 主训练流程 ────────────────────────────────────────────────────────────

def main():
    """主训练流程：解析参数、构建 DataLoader/模型/优化器，训练并保存最优 checkpoint 与日志。"""
    args = parse_args()                                    # 解析命令行参数

    # 固定随机种子（与 train_biencoder 同一约定）
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 产物隔离：与 train_biencoder 同一约定，不传 --outdir 时行为完全不变。
    if args.outdir:
        global OUTPUT_DIR, CKPT_DIR, LOG_DIR
        OUTPUT_DIR = Path(args.outdir).resolve()
        CKPT_DIR = OUTPUT_DIR / "ckpt"
        LOG_DIR = OUTPUT_DIR

    CKPT_DIR.mkdir(parents=True, exist_ok=True)            # 创建 checkpoint 目录（已存在则跳过）
    LOG_DIR.mkdir(parents=True, exist_ok=True)             # 创建日志目录（已存在则跳过）

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择 CUDA/CPU
    print(f"设备: {device}")                               # 打印设备
    print(f"BERT 层数: {args.num_hidden_layers}  Epochs: {args.epochs}  "
          f"Batch size: {args.batch_size}")                # 打印关键超参

    #region 4.1 Tokenizer 与 DataLoader
    # ── Tokenizer & DataLoader ────────────────────────────────────────────
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)  # 加载 BERT 分词器
    print("\nDataLoader 构建中...")                            # 提示 DataLoader 构建
    train_loader, val_loader, _ = build_crossencoder_loaders(  # 构建 CrossEncoder 的 train/val loader
        args.data_dir, tokenizer,
        max_length=args.max_length, batch_size=args.batch_size,
    )
    #endregion

    #region 4.2 构建模型
    # ── 模型 ─────────────────────────────────────────────────────────────
    print("\n构建模型...")                                     # 提示模型构建
    model = build_crossencoder(                                # 构建 CrossEncoder
        bert_path=args.bert_path,                              # 使用指定 BERT 路径
        num_hidden_layers=args.num_hidden_layers,              # 使用指定 BERT 层数
    ).to(device)                                               # 移到设备
    #endregion

    #region 4.3 分层学习率与调度器
    # ── 分层学习率 ────────────────────────────────────────────────────────
    bert_params = list(model.bert.parameters())                # BERT 主体参数
    head_params = (list(model.dropout.parameters()) +          # 分类头参数：dropout
                   list(model.classifier.parameters()))        # 分类头参数：classifier

    optimizer = AdamW([                                       # AdamW 优化器
        {"params": bert_params, "lr": args.lr},               # BERT 层学习率 args.lr
        {"params": head_params, "lr": args.lr * args.head_lr_mult},  # 分类头学习率 = args.lr * 倍数
    ], weight_decay=0.01)

    total_steps  = len(train_loader) * args.epochs // args.grad_accum  # 总更新步数（考虑梯度累积）
    warmup_steps = int(total_steps * args.warmup_ratio)                # warmup 步数
    scheduler = get_linear_schedule_with_warmup(                       # 线性 warmup/衰减调度器
        optimizer,                                                     # 优化器
        num_warmup_steps=warmup_steps,                                 # warmup 步数
        num_training_steps=total_steps,                                # 总训练步数
    )
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")   # 打印步数信息
    #endregion

    #region 4.4 损失函数
    # AFQMC 正负比约 31%:69%，CrossEntropyLoss 默认不加权
    # 如需加权，可参考 bert_text_classification 的 compute_class_weight 做法
    criterion = nn.CrossEntropyLoss()                          # 交叉熵损失；默认不加权
    #endregion

    #region 4.5 训练循环
    # ── 训练循环 ──────────────────────────────────────────────────────────
    ckpt_path   = CKPT_DIR / "crossencoder_best.pt"            # 最优 checkpoint 保存路径
    best_val_f1 = 0.0                                          # 记录最优验证 F1
    log_records = []                                           # 每个 epoch 的日志记录列表

    for epoch in range(1, args.epochs + 1):                    # 逐 epoch 训练
        t0 = time.time()                                       # 记录 epoch 开始时间

        train_loss, train_acc = train_one_epoch(               # 训练一个 epoch
            model, train_loader, optimizer, scheduler, criterion,
            device, epoch, args.epochs, args.grad_accum,
        )

        val_metrics = eval_crossencoder(model, val_loader, device)  # 验证集评估，返回 accuracy/f1
        elapsed = time.time() - t0                             # 本 epoch 耗时秒

        val_acc = val_metrics["accuracy"]                      # 验证准确率
        val_f1  = val_metrics["f1"]                            # 验证 F1
        print(f"Epoch {epoch}/{args.epochs} | "                # 打印本 epoch 指标
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} | "
              f"{elapsed:.0f}s")

        log_records.append({                                   # 记录本 epoch 指标
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_acc": val_acc, "val_f1": val_f1, "elapsed_s": elapsed,
        })

        if val_f1 > best_val_f1:                               # 验证 F1 提升则保存最优
            best_val_f1 = val_f1                               # 更新最优 F1
            torch.save({                                       # 保存 checkpoint
                "epoch":      epoch,                           # 当前 epoch
                "state_dict": model.state_dict(),              # 模型参数
                "val_acc":    val_acc,                         # 验证准确率
                "val_f1":     val_f1,                          # 验证 F1
                "args":       vars(args),                      # 命令行参数
            }, ckpt_path)                                      # 写入 ckpt_path
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1={val_f1:.4f})")  # 提示已保存
    #endregion

    #region 4.6 训练完成，保存日志
    # ── 训练完成，保存日志 ────────────────────────────────────────────────
    log_path = LOG_DIR / "crossencoder_log.json"               # 训练日志路径
    with open(log_path, "w", encoding="utf-8") as f:           # 打开日志文件写入
        json.dump(log_records, f, ensure_ascii=False, indent=2)  # 保存 JSON 日志，保留中文
    print(f"\n训练完成。最优 val_f1={best_val_f1:.4f}")         # 打印最优 F1
    print(f"训练日志 → {log_path}")                            # 打印日志路径
    print(f"最优 checkpoint → {ckpt_path}")                    # 打印 checkpoint 路径
    print(f"\n运行评估：python evaluate.py --model_type crossencoder --ckpt {ckpt_path}")  # 打印后续评估命令
    #endregion
#endregion


#region 5. 参数解析   【函数:parse_args(),return argparse.Namespace】
# ── 参数解析 ──────────────────────────────────────────────────────────────

def parse_args():
    """解析命令行参数并返回 argparse.Namespace。"""
    parser = argparse.ArgumentParser(description="CrossEncoder 训练（交互型文本匹配）")
    # BERT 模型路径
    parser.add_argument("--bert_path",         default=str(BERT_PATH),   type=str)
    # 数据目录
    parser.add_argument("--data_dir",          default=str(DATA_DIR),    type=str)
    # BERT Transformer 层数（默认 4 层；全量 12 层留给学生自行实验）
    parser.add_argument("--num_hidden_layers", default=4,    type=int,
                        help="BERT Transformer 层数（默认 4 层；全量 12 层留给学生自行实验）")
    # 训练 epoch 数
    parser.add_argument("--epochs",            default=3,    type=int)
    # batch size
    parser.add_argument("--batch_size",        default=32,   type=int)
    # 句对总最大 token 数（两句拼接，建议 128）
    parser.add_argument("--max_length",        default=128,  type=int,
                        help="句对总最大 token 数（两句拼接，建议 128）")
    # BERT 层学习率
    parser.add_argument("--lr",                default=2e-5, type=float, help="BERT 层学习率")
    # 分类头学习率倍数
    parser.add_argument("--head_lr_mult",      default=5.0,  type=float, help="分类头学习率倍数")
    # warmup 比例
    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
    # 梯度累积步数
    parser.add_argument("--grad_accum",        default=1,    type=int)
    # 产物根目录（默认项目 outputs/；批量实验时传独立目录，避免 checkpoint 互相覆盖）
    parser.add_argument("--outdir",            default="",   type=str,
                        help="产物根目录（默认项目 outputs/）；批量实验时每条传独立目录")
    # 随机种子（同配置重复跑要一致，否则消融差值混入随机波动）
    parser.add_argument("--seed",              default=42,   type=int,
                        help="随机种子")
    return parser.parse_args()
#endregion


#region 6. 程序入口
if __name__ == "__main__":
    main()  # 运行主训练流程
#endregion
