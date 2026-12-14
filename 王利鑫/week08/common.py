# -*- coding: utf-8 -*-
"""LCQMC 语义匹配：Bi-Encoder / Cross-Encoder 共用的数据读取与指标工具。

数据格式（LCQMC）：每行 "句子1<TAB>句子2<TAB>标签"，标签 1=相似 / 0=不相似。
"""
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

ID2LABEL = {0: "不相似", 1: "相似"}


def read_lcqmc(path):
    """读 LCQMC 数据，返回 [(s1, s2, label), ...]。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            rows.append((parts[0].strip(), parts[1].strip(), int(parts[2].strip())))
    return rows


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(labels, preds):
    """计算准确率 / macro P-R-F1 / 各类别指标 / 混淆矩阵。

    混淆矩阵按 labels=[0, 1] 排列，返回 [[TN, FP], [FN, TP]]（行=真实，列=预测）。
    """
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    acc = float(accuracy_score(labels, preds))
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(labels, preds, labels=[0, 1]).tolist()
    return {
        "accuracy": acc,
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "class_0": {"precision": float(p_c[0]), "recall": float(r_c[0]), "f1": float(f1_c[0])},
        "class_1": {"precision": float(p_c[1]), "recall": float(r_c[1]), "f1": float(f1_c[1])},
        "confusion_matrix": cm,
    }


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_curves(history, path):
    """绘制 train/val loss 与 val acc/F1 的折线图。history 为每轮 dict 的列表。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    xs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(xs, [h["train_loss"] for h in history], "o-", label="train loss")
    ax1.plot(xs, [h["val_loss"] for h in history], "s-", label="val loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(xs, [h["val_acc"] for h in history], "o-", label="val acc")
    ax2.plot(xs, [h["val_f1"] for h in history], "s-", label="val F1")
    ax2.set_title("Accuracy / F1")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("score")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, path, labels=("不相似", "相似")):
    """把 2x2 混淆矩阵画成热力图并保存。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_csv(cm, path):
    """混淆矩阵存为 CSV（行=真实，列=预测）。"""
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["真实\\预测", "0(不相似)", "1(相似)"])
        w.writerow(["0(不相似)"] + [int(x) for x in cm[0]])
        w.writerow(["1(相似)"] + [int(x) for x in cm[1]])
