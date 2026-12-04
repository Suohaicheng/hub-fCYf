# -*- coding: utf-8 -*-
"""两种匹配范式的模型定义。

设计要点：
  - 统一用 AutoConfig / AutoModel 加载，支持任意 BERT 系中文基模
  - num_hidden_layers 可从 config 覆盖，实现「截断层数」的等预算对照
  - 显式 return_dict=True：transformers 5.x 默认可能返回 tuple
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


def load_tokenizer(model_path):
    return AutoTokenizer.from_pretrained(str(model_path))


def _load_backbone(model_path, num_hidden_layers=None):
    """加载 BERT 骨干；num_hidden_layers 只保留前 N 层（其余权重丢弃）。"""
    cfg = AutoConfig.from_pretrained(str(model_path))
    if num_hidden_layers is not None:
        if num_hidden_layers > cfg.num_hidden_layers:
            raise ValueError(
                f"num_hidden_layers={num_hidden_layers} 超过模型自带的 "
                f"{cfg.num_hidden_layers} 层（{model_path}）"
            )
        cfg.num_hidden_layers = num_hidden_layers
    model = AutoModel.from_pretrained(str(model_path), config=cfg)
    return model, cfg


class BiEncoder(nn.Module):
    """表示型：共享骨干分别编码两句 → 池化 → L2 归一化 → 点积即余弦。"""

    def __init__(self, model_path, num_hidden_layers=None, pool="mean", dropout=0.1):
        super().__init__()
        assert pool in ("cls", "mean", "max"), f"pool 不支持：{pool}"
        self.bert, self.config = _load_backbone(model_path, num_hidden_layers)
        self.pool = pool
        self.dropout = nn.Dropout(dropout)

    def _pooling(self, last_hidden, attention_mask):
        if self.pool == "cls":
            return last_hidden[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        if self.pool == "mean":
            return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        masked = last_hidden + (1.0 - mask) * -1e9
        return masked.max(dim=1).values

    def encode(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        vec = self._pooling(out.last_hidden_state, attention_mask)
        return F.normalize(self.dropout(vec), p=2, dim=-1)

    def forward(self, a, b):
        """a/b 是 dict（input_ids / attention_mask / token_type_ids）。"""
        return self.encode(**a), self.encode(**b)


class CrossEncoder(nn.Module):
    """交互型：两句拼接后全层交互，CLS 接二分类头。"""

    def __init__(self, model_path, num_hidden_layers=None, dropout=0.1):
        super().__init__()
        self.bert, self.config = _load_backbone(model_path, num_hidden_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_vec = self.dropout(out.last_hidden_state[:, 0, :])
        return self.classifier(cls_vec)


def build_model(arch, model_path, num_hidden_layers=None, **kwargs):
    if arch == "biencoder":
        return BiEncoder(model_path, num_hidden_layers=num_hidden_layers, **kwargs)
    if arch == "crossencoder":
        return CrossEncoder(model_path, num_hidden_layers=num_hidden_layers, **kwargs)
    raise ValueError(f"未知范式：{arch}")


def count_params_m(model) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 2)


def split_param_groups(model, lr, head_lr_mult):
    """骨干用小学习率，任务头（分类层）放大；BiEncoder 没有额外头就只返回一组。"""
    head_params, backbone_params, head_ids = [], [], set()
    for name, p in model.named_parameters():
        if name.startswith("bert."):
            backbone_params.append(p)
        else:
            head_params.append(p)
            head_ids.add(id(p))
    groups = [{"params": backbone_params, "lr": lr, "name": "backbone"}]
    if head_params:
        groups.append({"params": head_params, "lr": lr * head_lr_mult, "name": "head"})
    return groups
