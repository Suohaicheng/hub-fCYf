"""
统一评测口径（所有模型、所有数据集共用这一把尺子）

三个指标必须同时报：
  Acc             —— 会被多数类托底，不能单独看
  F1(weighted)    —— 课程选 checkpoint 的默认口径
  F1(正例)         —— 真正衡量「能不能找出相似句」的少数类能力

LCQMC val/test 是 50:50，AFQMC val 是 31:69，BQ 是 50:50。
换数据集之后类别比例变了，同一套口径才能横向比。

阈值搜索：BiEncoder 输出余弦相似度、CrossEncoder 输出 softmax 概率，都需要一个切点。
这里用**分数实际区间**上等距 201 个点搜 weighted F1 最高点（比固定 0~1 的 101 点更细，
且对相似度集中在 0.3~0.9 的模型不会浪费分辨率）。阈值会写进 checkpoint / 结果 JSON，
推理与跨域评测都直接读，避免「评估搜一次、上线再拍一次」。
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def binary_metrics(labels, preds, scores=None) -> dict:
    """三指标 + 正例 precision/recall + AUC"""
    m = {
        "accuracy": float(accuracy_score(labels, preds)),
        # ⚠ sklearn 不写 average 默认是 binary，必须显式声明
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)),
        "precision_pos": float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        "recall_pos": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
    }
    if scores is not None:
        try:
            m["auc"] = float(roc_auc_score(labels, scores))
        except ValueError:      # 只有一个类别
            m["auc"] = float("nan")
    return m


def find_best_threshold(scores, labels, n_candidates: int = 201):
    """
    在 [min(score), max(score)] 上等距枚举，返回 weighted F1 最高的阈值。
    返回 (阈值, 最优 weighted F1, 阈值曲线)
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    low, high = float(scores.min()), float(scores.max())
    if high <= low:
        high = low + 1e-6
    best_t, best_f1, curve = float(low), -1.0, []
    for t in np.linspace(low, high, n_candidates):
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        curve.append((float(t), float(f1)))
        if f1 > best_f1:
            best_f1, best_t = float(f1), float(t)
    return best_t, float(best_f1), curve


@torch.no_grad()
def score_biencoder(model, loader, device):
    """跑一遍 loader，返回 (余弦相似度列表, 标签列表)"""
    model.eval()
    sims, labels = [], []
    for batch in loader:
        a = {"input_ids": batch["input_ids_a"].to(device),
             "attention_mask": batch["attention_mask_a"].to(device),
             "token_type_ids": batch["token_type_ids_a"].to(device)}
        b = {"input_ids": batch["input_ids_b"].to(device),
             "attention_mask": batch["attention_mask_b"].to(device),
             "token_type_ids": batch["token_type_ids_b"].to(device)}
        u, v = model(a, b)
        sims.extend(torch.cosine_similarity(u, v, dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    return sims, labels


@torch.no_grad()
def score_crossencoder(model, loader, device):
    """跑一遍 loader，返回 (P(相似) 概率列表, 标签列表)"""
    model.eval()
    probs, labels = [], []
    for batch in loader:
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device),
                       batch["token_type_ids"].to(device))
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
        labels.extend(batch["label"].tolist())
    return probs, labels


def eval_biencoder(model, loader, device, threshold: float | None = None):
    """
    threshold=None → 在当前数据上搜阈值（训练中每 epoch 用）；
    threshold=0.xx → 用固定阈值（跨域评测 / 复现旧口径时用）。
    """
    sims, labels = score_biencoder(model, loader, device)
    curve = None
    if threshold is None:
        threshold, _, curve = find_best_threshold(sims, labels)
    preds = (np.asarray(sims) >= threshold).astype(int)
    result = binary_metrics(labels, preds, scores=sims)
    result.update({"threshold": float(threshold), "scores": sims, "labels": labels})
    if curve is not None:
        result["threshold_curve"] = curve
    return result


def eval_crossencoder(model, loader, device, threshold: float = 0.5):
    """argmax 等价于对 P(相似) 取 0.5 阈值；也可传入标定后的阈值做对比"""
    probs, labels = score_crossencoder(model, loader, device)
    preds = (np.asarray(probs) >= threshold).astype(int)
    result = binary_metrics(labels, preds, scores=probs)
    result.update({"threshold": float(threshold), "scores": probs, "labels": labels})
    return result
