"""BiEncoder / CrossEncoder（AutoModel 通用底座，支持 BERT / RoBERTa 等任意基模）"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class BiEncoder(nn.Module):
    """表示型（Sentence-BERT）：两句共享编码器 → mean-pool → L2 归一化 → 余弦相似度"""

    def __init__(self, backbone: str, num_hidden_layers: int | None = None,
                 pool: str = "mean", dropout: float = 0.1):
        super().__init__()
        cfg = AutoConfig.from_pretrained(backbone)
        if num_hidden_layers:
            cfg.num_hidden_layers = num_hidden_layers
        self.bert = AutoModel.from_pretrained(backbone, config=cfg)
        self.model_type = cfg.model_type
        self.pool = pool
        self.drop = nn.Dropout(dropout)

    def encode(self, **kw):
        kw.pop("return_dict", None)
        out = self.bert(return_dict=True, **kw)
        h, mask = out.last_hidden_state, kw["attention_mask"]
        if self.pool == "cls":
            vec = h[:, 0]
        else:
            m = mask.unsqueeze(-1).float()
            vec = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return F.normalize(self.drop(vec), p=2, dim=-1)

    def forward(self, batch_a, batch_b):
        return self.encode(**batch_a), self.encode(**batch_b)


class CrossEncoder(nn.Module):
    """交互型：[CLS] s1 [SEP] s2 [SEP] 整段过编码器 → CLS → Linear(2)"""

    def __init__(self, backbone: str, num_hidden_layers: int | None = None,
                 dropout: float = 0.1):
        super().__init__()
        cfg = AutoConfig.from_pretrained(backbone)
        if num_hidden_layers:
            cfg.num_hidden_layers = num_hidden_layers
        self.bert = AutoModel.from_pretrained(backbone, config=cfg)
        self.model_type = cfg.model_type
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(cfg.hidden_size, 2)

    def forward(self, **kw):
        kw.pop("labels", None)
        out = self.bert(return_dict=True, **kw)
        return self.classifier(self.drop(out.last_hidden_state[:, 0]))


def build(arch: str, backbone: str, num_hidden_layers: int | None, pool: str = "mean",
          dropout: float = 0.1):
    if arch == "bi":
        return BiEncoder(backbone, num_hidden_layers, pool=pool, dropout=dropout)
    if arch == "cross":
        return CrossEncoder(backbone, num_hidden_layers, dropout=dropout)
    raise ValueError(arch)
