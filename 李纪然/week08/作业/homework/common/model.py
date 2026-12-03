"""
两种匹配范式的模型定义（作业版）

BiEncoder（表示型 / 双塔）
  s1 ─┐
      ├─ 共享 BERT → pooling → L2 归一化 → u
  s2 ─┘                                    v
  score = cos(u, v)          ← 训练时成对，推理时两句可以分开、文档可离线编码

CrossEncoder（交互型 / 精排）
  [CLS] s1 [SEP] s2 [SEP] → BERT 全层跨句 Self-Attention → h[CLS] → Linear → logits
  score = softmax(logits)    ← 每对候选一次完整前向，只适合小候选集精排

与课程快照的差别（都是作业里为了「跑更多组实验」做的工程改动）：
  1. token_type_ids 可选：RoBERTa 系 tokenizer 不返回它，这里缺省补 0，
     一份代码同时兼容 BERT / RoBERTa-wwm / MacBERT 三种基模。
  2. num_hidden_layers 可配置：默认 4 层（约 1/3 计算量），换 12 层只改一个参数。
  3. 池化可选 cls / mean / max，默认 mean（Sentence-BERT 结论：短句相似度 mean 更稳）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel


def _load_bert(model_dir: str, num_hidden_layers: int | None):
    config = BertConfig.from_pretrained(model_dir)
    if num_hidden_layers is not None:
        config.num_hidden_layers = num_hidden_layers
    return BertModel.from_pretrained(model_dir, config=config), config


class BiEncoder(nn.Module):
    def __init__(self, model_dir: str, pool: str = "mean", dropout: float = 0.1,
                 num_hidden_layers: int | None = 4):
        super().__init__()
        assert pool in ("cls", "mean", "max"), f"pool 须为 cls/mean/max，收到 {pool}"
        self.bert, self.config = _load_bert(model_dir, num_hidden_layers)
        self.pool = pool
        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids, attention_mask, token_type_ids=None):
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, return_dict=True)
        vec = self._pool(out.last_hidden_state, attention_mask)
        vec = self.dropout(vec)
        # L2 归一化后 cos(u,v) == u·v，检索时内积索引即可
        return F.normalize(vec, p=2, dim=-1)

    def forward(self, batch_a: dict, batch_b: dict):
        return self.encode(**batch_a), self.encode(**batch_b)

    def _pool(self, h, attention_mask):
        if self.pool == "cls":
            return h[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        if self.pool == "mean":
            return (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        masked = h + (1 - mask) * (-1e9)
        return masked.max(1).values


class CrossEncoder(nn.Module):
    def __init__(self, model_dir: str, dropout: float = 0.1,
                 num_hidden_layers: int | None = 4):
        super().__init__()
        self.bert, self.config = _load_bert(model_dir, num_hidden_layers)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, return_dict=True)
        return self.classifier(self.dropout(out.last_hidden_state[:, 0, :]))   # [B, 2]


def build_biencoder(model_dir, pool="mean", num_hidden_layers=4, dropout=0.1):
    model = BiEncoder(model_dir, pool=pool, dropout=dropout, num_hidden_layers=num_hidden_layers)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  BiEncoder  层数={num_hidden_layers or 12} pool={pool} 参数量={n:.1f}M")
    return model


def build_crossencoder(model_dir, num_hidden_layers=4, dropout=0.1):
    model = CrossEncoder(model_dir, dropout=dropout, num_hidden_layers=num_hidden_layers)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  CrossEncoder 层数={num_hidden_layers or 12} 参数量={n:.1f}M")
    return model
