# -*- coding: utf-8 -*-
"""
Bi-Encoder（双塔 / 孪生编码器）—— LCQMC 文本语义匹配微调。

思路：两个句子分别通过同一个 macbert 编码器得到句向量（mean pooling），
再把 [u; v; |u-v|; u*v] 拼接后接一个二分类头。两个塔共享权重。

基模：hfl/chinese-macbert-base（本地目录，不联网下载，目录约定同 week07）。

用法：
    python biencoder.py --model_dir <包含 chinese-macbert-base 的父目录>
    python biencoder.py --model_path <模型完整路径>

早停策略：
    每轮在验证集上评估，记录效果最好（monitor 指标最高）的模型权重；
    若连续 patience 轮没有提升则提前停止（不是立即停，会再观察几轮）。
"""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from common import (compute_metrics, plot_confusion_matrix, plot_curves,
                    read_lcqmc, save_confusion_matrix_csv, save_json, set_seed)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_MODEL_DIR = Path("C:/task/bert-cl/models")   # 同 week07 的模型目录约定
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output"
MODEL_NAME = "chinese-macbert-base"
RUN_NAME = "biencoder"


# ---------------------------------------------------------------------------
# 模型：共享权重的双塔 + 拼接分类头
# ---------------------------------------------------------------------------
class BiEncoder(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_path)
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(self.backbone.config.hidden_dropout_prob)
        # u, v, |u-v|, u*v 共 4 份向量
        self.classifier = nn.Linear(hidden * 4, 2)

    @staticmethod
    def mean_pool(last_hidden, mask):
        mask = mask.unsqueeze(-1).float()
        s = (last_hidden * mask).sum(1)
        c = mask.sum(1).clamp(min=1e-9)
        return s / c

    def forward(self, input_ids_a, mask_a, input_ids_b, mask_b):
        out_a = self.backbone(input_ids=input_ids_a, attention_mask=mask_a)
        out_b = self.backbone(input_ids=input_ids_b, attention_mask=mask_b)
        u = self.mean_pool(out_a.last_hidden_state, mask_a)
        v = self.mean_pool(out_b.last_hidden_state, mask_b)
        feats = torch.cat([u, v, (u - v).abs(), u * v], dim=-1)
        return self.classifier(self.dropout(feats))


# ---------------------------------------------------------------------------
# 数据：两句分别编码
# ---------------------------------------------------------------------------
class PairDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        ids_a, mask_a, ids_b, mask_b, labels = [], [], [], [], []
        for s1, s2, lab in rows:
            a = tokenizer(s1, max_length=max_length, truncation=True, padding="max_length")
            b = tokenizer(s2, max_length=max_length, truncation=True, padding="max_length")
            ids_a.append(a["input_ids"])
            mask_a.append(a["attention_mask"])
            ids_b.append(b["input_ids"])
            mask_b.append(b["attention_mask"])
            labels.append(lab)
        self.ids_a = torch.tensor(ids_a, dtype=torch.long)
        self.mask_a = torch.tensor(mask_a, dtype=torch.long)
        self.ids_b = torch.tensor(ids_b, dtype=torch.long)
        self.mask_b = torch.tensor(mask_b, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids_a": self.ids_a[i],
            "mask_a": self.mask_a[i],
            "input_ids_b": self.ids_b[i],
            "mask_b": self.mask_b[i],
            "labels": self.labels[i],
        }


# ---------------------------------------------------------------------------
# 训练 / 评估
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler,
                    device, amp, epoch, epochs):
    model.train()
    total_loss, total = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs} train", leave=False, ncols=100)
    for batch in pbar:
        ids_a = batch["input_ids_a"].to(device)
        mask_a = batch["mask_a"].to(device)
        ids_b = batch["input_ids_b"].to(device)
        mask_b = batch["mask_b"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(ids_a, mask_a, ids_b, mask_b)
            loss = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        n = labels.size(0)
        total_loss += loss.item() * n
        total += n
        pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total_loss / total:.4f}")
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, amp):
    model.eval()
    total_loss, total = 0.0, 0
    all_labels, all_preds = [], []
    for batch in tqdm(loader, desc="eval", leave=False, ncols=100):
        ids_a = batch["input_ids_a"].to(device)
        mask_a = batch["mask_a"].to(device)
        ids_b = batch["input_ids_b"].to(device)
        mask_b = batch["mask_b"].to(device)
        labels = batch["labels"].to(device)

        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(ids_a, mask_a, ids_b, mask_b)
            loss = loss_fn(logits, labels)
        preds = logits.argmax(-1)

        n = labels.size(0)
        total_loss += loss.item() * n
        total += n
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    return total_loss / total, metrics


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="LCQMC Bi-Encoder 微调")
    ap.add_argument("--model_dir", type=str, default=str(DEFAULT_MODEL_DIR),
                    help="模型所在父目录（含 chinese-macbert-base 子文件夹）")
    ap.add_argument("--model_path", type=str, default="",
                    help="直接指定模型完整路径（优先于 --model_dir）")
    ap.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=3,
                    help="连续多少轮 monitor 不提升就早停（再观察几轮，不立即停）")
    ap.add_argument("--monitor", type=str, default="accuracy", choices=["accuracy", "f1"],
                    help="早停/选最优模型所监控的验证集指标")
    ap.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    ap.add_argument("--no_fp16", dest="fp16", action="store_false")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.fp16 and device.type == "cuda"

    # ---- 模型路径（本地，不联网，同 week07 约定）----
    model_path = args.model_path or str(Path(args.model_dir) / MODEL_NAME)
    if not Path(model_path).exists():
        print(f"[错误] 找不到模型目录: {model_path}")
        print(f"       请用 --model_dir 或 --model_path 指定本地模型路径。")
        return

    data_dir = Path(args.data_dir)
    run_dir = Path(args.output_dir) / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"算法: Bi-Encoder   模型: {model_path}")
    print(f"device={device}  fp16={amp}  monitor={args.monitor}  patience={args.patience}")
    print("=" * 70)

    # ---- 数据 ----
    print("读取数据 ...")
    train_rows = read_lcqmc(data_dir / "LCQMC.train.data")
    dev_rows = read_lcqmc(data_dir / "LCQMC.valid.data")
    test_rows = read_lcqmc(data_dir / "LCQMC.test.data")
    print(f"样本数  train/dev/test = {len(train_rows)}/{len(dev_rows)}/{len(test_rows)}")

    # ---- tokenizer / 模型 / 数据集 ----
    print("加载 tokenizer + 模型 ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = BiEncoder(model_path).to(device)

    train_ds = PairDataset(train_rows, tokenizer, args.max_length)
    dev_ds = PairDataset(dev_rows, tokenizer, args.max_length)
    test_ds = PairDataset(test_rows, tokenizer, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    print(f"每 epoch {len(train_loader)} 个 batch")

    # ---- 优化器 + 调度器 ----
    no_decay = ["bias", "LayerNorm.weight"]
    decay = [p for n, p in model.named_parameters()
             if not any(nd in n for nd in no_decay)]
    no_dec = [p for n, p in model.named_parameters()
              if any(nd in n for nd in no_decay)]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_dec, "weight_decay": 0.0}],
        lr=args.lr,
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    loss_fn = nn.CrossEntropyLoss()

    # ---- 训练 + 早停 + 记录最优模型 ----
    best_metric = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler,
                                     scaler, device, amp, epoch, args.epochs)
        val_loss, val_m = evaluate(model, dev_loader, loss_fn, device, amp)
        val_acc = val_m["accuracy"]
        val_f1 = val_m["macro_f1"]
        val_monitor = val_acc if args.monitor == "accuracy" else val_f1

        improved = val_monitor > best_metric
        if improved:
            best_metric = val_monitor
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, run_dir / "best_model.pt")   # 每轮发现更好就落盘
            patience_counter = 0
        else:
            patience_counter += 1

        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_acc": val_acc, "val_f1": val_f1,
            "monitor": args.monitor, "val_monitor": val_monitor,
            "best": bool(improved), "patience_counter": patience_counter,
        })
        print(f"epoch {epoch}/{args.epochs}  train_loss {train_loss:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  val_F1 {val_f1:.4f}"
              f"{'  *best*' if improved else ''}  (no_improve={patience_counter}/{args.patience})")

        if patience_counter >= args.patience:
            print(f"[早停] 连续 {args.patience} 轮 {args.monitor} 未提升，"
                  f"在第 {epoch} 轮停止，选用第 {best_epoch} 轮最优模型。")
            break

    # ---- 画训练曲线 ----
    plot_curves(history, run_dir / "training_curves.png")

    # ---- 载入最优模型，测试集评估 ----
    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_m = evaluate(model, test_loader, loss_fn, device, amp)

    print("\n" + "=" * 70)
    print(f"测试集结果 (Bi-Encoder, 最优第 {best_epoch} 轮)")
    print(f"  accuracy        : {test_m['accuracy']:.4f}")
    print(f"  macro F1        : {test_m['macro_f1']:.4f}")
    print(f"  类别0 F1        : {test_m['class_0']['f1']:.4f}")
    print(f"  类别1 F1        : {test_m['class_1']['f1']:.4f}")
    print(f"  混淆矩阵 [[TN,FP],[FN,TP]]: {test_m['confusion_matrix']}")
    print("=" * 70)

    # ---- 保存结果 ----
    plot_confusion_matrix(test_m["confusion_matrix"], run_dir / "confusion_matrix.png")
    save_confusion_matrix_csv(test_m["confusion_matrix"], run_dir / "confusion_matrix.csv")

    metrics = {
        "algorithm": "biencoder",
        "model_path": model_path,
        "base_model": "hfl/chinese-macbert-base",
        "monitor": args.monitor,
        "patience": args.patience,
        "best_epoch": best_epoch,
        "best_val_monitor": best_metric,
        "test_loss": test_loss,
        "test": test_m,
        "history": history,
        "config": vars(args),
    }
    save_json(metrics, run_dir / "metrics.json")
    print(f"\n结果已保存到: {run_dir}/  "
          f"(best_model.pt / metrics.json / confusion_matrix.csv / "
          f"confusion_matrix.png / training_curves.png)")


if __name__ == "__main__":
    main()
