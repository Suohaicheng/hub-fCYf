# -*- coding: utf-8 -*-
"""字符级 Transformer 的推理实现。

结构、特殊 token 与 chat 模板与 week5 训练脚本保持一致，确保 ``sft_best.pt``
可以直接加载。这里只保留推理必需的部分，不依赖原作业目录。
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

try:  # 延迟到运行时给出更友好的错误信息
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - 由 runtime 统一处理
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


PAD, USER, ASSISTANT, END = 0, 1, 2, 3
SPECIALS = ["<pad>", "<|user|>", "<|assistant|>", "<|end|>"]


def torch_load(path: str, device: str = "cpu") -> dict:
    """兼容新旧 PyTorch 的 checkpoint 读取。"""
    if torch is None:
        raise RuntimeError("PyTorch 未安装")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch < 2.0 没有 weights_only
        return torch.load(path, map_location=device)


def encode(text: str, char2idx: Dict[str, int]) -> List[int]:
    return [char2idx[c] for c in text if c in char2idx]


def decode(ids: Iterable[int], idx2char: Dict[int, str]) -> str:
    return "".join(idx2char.get(i, "") for i in ids if i >= len(SPECIALS))


def causal_mask(size: int, device):
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)


class TransformerLM(nn.Module):
    """与 week5/language_model_transformer.py 中的结构完全一致。"""

    def __init__(self, vocab_size: int, d_model: int = 192, n_head: int = 4,
                 n_layer: int = 4, max_len: int = 256, dropout: float = 0.1,
                 use_pos: bool = True, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.use_pos = use_pos
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model) if use_pos else None
        self.drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layer, norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying

        nn.init.normal_(self.tok.weight, std=0.02)
        if self.pos is not None:
            nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, idx, pad_mask=None):
        x = self.tok(idx)
        if self.use_pos:
            x = x + self.pos(torch.arange(idx.size(1), device=idx.device))
        x = self.drop(x)
        mask = causal_mask(idx.size(1), idx.device) if self.causal else None
        x = self.encoder(x, mask=mask, src_key_padding_mask=pad_mask)
        return self.head(x)


def build_from_checkpoint(ckpt: dict, device: str = "cpu") -> Tuple[TransformerLM, dict]:
    """按 checkpoint 中保存的超参重建模型。"""
    args = ckpt["args"]
    model = TransformerLM(
        vocab_size=len(ckpt["char2idx"]),
        d_model=int(args["d_model"]),
        n_head=int(args["heads"]),
        n_layer=int(args["layers"]),
        max_len=int(args["seq_len"]),
        dropout=0.0,
        use_pos=True,
        causal=True,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, args


@torch.no_grad() if torch is not None else (lambda f: f)
def generate(
    model: TransformerLM,
    char2idx: Dict[str, int],
    idx2char: Dict[int, str],
    instruction: str,
    max_new: int = 96,
    temperature: float = 0.0,
    top_k: int = 0,
    device: str | None = None,
    rep_penalty: float = 1.3,
) -> str:
    """按 ``<|user|>指令<|assistant|>回答<|end|>`` 模板生成。"""
    if torch is None:
        raise RuntimeError("PyTorch 未安装")
    device = device or str(next(model.parameters()).device)
    prompt = [USER] + encode(instruction, char2idx) + [ASSISTANT]
    out = list(prompt)
    seq_len = model.pos.num_embeddings if model.pos is not None else 512

    for _ in range(max(0, int(max_new))):
        logits = model(torch.tensor([out[-seq_len:]], device=device))[0, -1]
        logits = logits.float().cpu()
        logits[PAD] = float("-inf")
        if rep_penalty and rep_penalty > 1.0:
            for token in set(out[len(prompt):]):
                logits[token] = logits[token] / rep_penalty if logits[token] > 0 \
                    else logits[token] * rep_penalty
        if temperature <= 0.01:
            nxt = int(logits.argmax())
        else:
            logits = logits / max(temperature, 1e-5)
            if top_k and top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.numel()))
                logits[logits < values[-1]] = float("-inf")
            nxt = int(torch.multinomial(F.softmax(logits, dim=-1), 1))
        if nxt == END:
            break
        out.append(nxt)
    return decode(out[len(prompt):], idx2char).strip()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
