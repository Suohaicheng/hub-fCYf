# -*- coding: utf-8 -*-
"""评估指标：一套尺子量所有实验。

口径约定（写进报告）：
  - 三类指标同时报：Acc / F1(weighted) / F1(正例)
  - 阈值只在验证集上搜，测试集沿用该阈值，不二次搜索
  - ROC-AUC 只对双塔有（连续相似度）；交互型输出 argmax，没有阈值
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def binary_metrics(labels, preds) -> dict:
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    m = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)),
        "n": int(len(labels)),
        "pos_rate": float(labels.mean()),
    }
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    m["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return m


def find_best_threshold(scores, labels, n_candidates: int = 101,
                        low: float = 0.0, high: float = 1.0) -> tuple[float, float]:
    """在 [low, high] 上等距枚举，返回 (最优阈值, 该阈值下的 weighted F1)。"""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    best_f1, best_t = -1.0, 0.5
    for t in np.linspace(low, high, n_candidates):
        f1 = f1_score(labels, (scores >= t).astype(int), average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, float(best_f1)


def _to_device(batch, device, prefix=""):
    keys = ["input_ids", "attention_mask", "token_type_ids"]
    out = {}
    for k in keys:
        v = batch.get(f"{prefix}{k}")
        if v is not None:
            out[k] = v.to(device)
    return out


@torch.no_grad()
def predict_biencoder(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """返回 (相似度数组, 标签数组)。"""
    model.eval()
    sims, labels = [], []
    for batch in loader:
        emb_a, emb_b = model(_to_device(batch, device, "a_"), _to_device(batch, device, "b_"))
        sims.extend(F.cosine_similarity(emb_a, emb_b, dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    return np.array(sims), np.array(labels)


@torch.no_grad()
def predict_crossencoder(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """返回 (正类概率数组, 标签数组)，方便和双塔的分数画在同一张图上。"""
    model.eval()
    probs, labels = [], []
    for batch in loader:
        logits = model(**_to_device(batch, device))
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        labels.extend(batch["label"].tolist())
    return np.array(probs), np.array(labels)


def evaluate(arch, model, loader, device, threshold=None) -> dict:
    """
    统一评估入口。

    threshold=None  → 双塔在本次数据上搜阈值（只在验证集用！）
    threshold=float → 用给定阈值（测试集 / 跨域评测用）
    交互型忽略阈值，直接 argmax。
    """
    if arch == "biencoder":
        scores, labels = predict_biencoder(model, loader, device)
        if threshold is None:
            threshold, _ = find_best_threshold(scores, labels)
        preds = (scores >= threshold).astype(int)
        result = binary_metrics(labels, preds)
        result["threshold"] = round(float(threshold), 4)
        try:
            result["auc"] = float(roc_auc_score(labels, scores))
        except ValueError:
            result["auc"] = float("nan")
        result["scores"] = scores.tolist()
    else:
        scores, labels = predict_crossencoder(model, loader, device)
        preds = (scores >= 0.5).astype(int)
        result = binary_metrics(labels, preds)
        result["threshold"] = 0.5
        try:
            result["auc"] = float(roc_auc_score(labels, scores))
        except ValueError:
            result["auc"] = float("nan")
        result["scores"] = scores.tolist()
    result["labels"] = labels.tolist()
    return result


def metrics_only(result: dict) -> dict:
    """剥掉逐样本分数，只留汇总指标（存结果时用，避免文件过大）。"""
    return {k: v for k, v in result.items() if k not in ("scores", "labels")}
