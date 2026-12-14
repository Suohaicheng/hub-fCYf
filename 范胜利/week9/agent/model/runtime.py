# -*- coding: utf-8 -*-
"""往期 SFT 模型的加载、健康检查与单例推理封装。"""
from __future__ import annotations

import importlib.util
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

DEFAULT_CKPT = Path(__file__).resolve().with_name("sft_best.pt")


class ModelUnavailable(RuntimeError):
    """模型文件或运行依赖缺失。"""


@dataclass
class ModelInfo:
    name: str = "week5-char-sft"
    checkpoint: str = ""
    params: int = 0
    vocab_size: int = 0
    d_model: int = 0
    heads: int = 0
    layers: int = 0
    seq_len: int = 0
    device: str = "cpu"
    load_ms: float = 0.0
    checkpoint_mb: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Generation:
    text: str
    latency_ms: float
    generated_chars: int
    chars_per_second: float
    attempts: int = 1
    warnings: list[str] = field(default_factory=list)


class LocalChatModel:
    """线程安全的懒加载推理器；同一进程内同一 checkpoint 只加载一次。"""

    _cache: Dict[tuple, "LocalChatModel"] = {}
    _cache_lock = threading.Lock()

    def __init__(self, checkpoint: str | Path = DEFAULT_CKPT,
                 device: str = "auto", max_new: int = 96):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.requested_device = device
        self.default_max_new = max_new
        self._model = None
        self._char2idx: dict = {}
        self._idx2char: dict = {}
        self._args: dict = {}
        self._info: Optional[ModelInfo] = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    # ---------- 工厂与状态 ----------
    @classmethod
    def get(cls, checkpoint: str | Path = DEFAULT_CKPT, device: str = "auto",
            max_new: int = 96) -> "LocalChatModel":
        key = (str(Path(checkpoint).expanduser().resolve()), device, int(max_new))
        with cls._cache_lock:
            if key not in cls._cache:
                cls._cache[key] = cls(checkpoint, device, max_new)
            return cls._cache[key]

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def info(self) -> Optional[ModelInfo]:
        return self._info

    def health(self) -> dict:
        """不触发模型加载的健康信息，供 Web / CLI 快速展示。"""
        exists = self.checkpoint.is_file()
        torch_ok = importlib.util.find_spec("torch") is not None
        payload = {
            "name": "week5-char-sft",
            "checkpoint": self.checkpoint.name,
            "checkpoint_exists": exists,
            "checkpoint_mb": round(self.checkpoint.stat().st_size / 1024 / 1024, 2) if exists else 0,
            "torch_installed": torch_ok,
            "loaded": self.loaded,
            "device": self._info.device if self._info else "not-loaded",
            "ready": bool(exists and torch_ok),
        }
        if self._info:
            payload.update(self._info.to_dict())
        return payload

    # ---------- 加载 ----------
    def _pick_device(self, torch_module) -> str:
        choice = (self.requested_device or "auto").lower()
        if choice != "auto":
            return choice
        if torch_module.cuda.is_available():
            return "cuda"
        # 这个 2.8M 参数的小模型在 MPS 上单次生成有 30s 级启动开销，
        # CPU 只需 0.1~0.3s；因此 auto 默认 CPU，MPS 需显式指定。
        return "cpu"

    def load(self) -> "LocalChatModel":
        if self._model is not None:
            return self
        with self._load_lock:
            if self._model is not None:
                return self
            if not self.checkpoint.is_file():
                raise ModelUnavailable(
                    f"找不到模型文件：{self.checkpoint}。"
                    "请确认 agent/model/sft_best.pt 随项目一起拷贝。"
                )
            if importlib.util.find_spec("torch") is None:
                raise ModelUnavailable(
                    "当前 Python 环境没有 PyTorch。请执行 "
                    "`pip install -r requirements.txt` 后重试；"
                    "CLI 的计算器/字数/知识库工具不受影响。"
                )

            import torch  # 延迟导入，保证无 torch 时其它工具仍可用

            # 避免小机器上 BLAS 线程争抢；可用环境变量覆盖。
            threads = int(os.environ.get("AGENT_TORCH_THREADS", "4"))
            if threads > 0:
                torch.set_num_threads(threads)

            from .transformer import build_from_checkpoint, torch_load

            device = self._pick_device(torch)
            t0 = time.perf_counter()
            ckpt = torch_load(str(self.checkpoint), "cpu")
            model, args = build_from_checkpoint(ckpt, device)
            self._model = model
            self._char2idx = ckpt["char2idx"]
            self._idx2char = {
                int(k): v for k, v in ckpt.get("idx2char", {}).items()
            }
            if not self._idx2char:
                self._idx2char = {i: c for c, i in self._char2idx.items()}
            self._args = args
            load_ms = (time.perf_counter() - t0) * 1000
            self._info = ModelInfo(
                checkpoint=str(self.checkpoint),
                params=sum(p.numel() for p in model.parameters()),
                vocab_size=len(self._char2idx),
                d_model=int(args["d_model"]),
                heads=int(args["heads"]),
                layers=int(args["layers"]),
                seq_len=int(args["seq_len"]),
                device=device,
                load_ms=round(load_ms, 1),
                checkpoint_mb=round(self.checkpoint.stat().st_size / 1024 / 1024, 2),
            )
        return self

    # ---------- 推理 ----------
    def generate(self, instruction: str, max_new: Optional[int] = None,
                 temperature: float = 0.0, top_k: int = 0,
                 rep_penalty: float = 1.3) -> Generation:
        instruction = (instruction or "").strip()
        if not instruction:
            raise ValueError("instruction 不能为空")
        self.load()

        from .transformer import generate as _generate

        max_new = self.default_max_new if max_new is None else int(max_new)
        max_new = max(1, min(max_new, 256))
        temperature = max(0.0, min(float(temperature), 2.0))
        top_k = max(0, int(top_k or 0))
        rep_penalty = max(1.0, min(float(rep_penalty), 2.0))
        warnings: list[str] = []

        t0 = time.perf_counter()
        with self._infer_lock:
            text = _generate(
                self._model, self._char2idx, self._idx2char, instruction,
                max_new=max_new, temperature=temperature, top_k=top_k,
                device=self._info.device if self._info else None,
                rep_penalty=rep_penalty,
            )
        latency = (time.perf_counter() - t0) * 1000
        text = text.replace("<|end|>", "").replace("<|assistant|>", "").strip()

        # 小模型的常见退化：空回答或整段复读。只提示，不在这里强行改写语义。
        if not text:
            warnings.append("模型返回空回答")
        if len(text) >= 20 and _repeat_ratio(text) > 0.55:
            warnings.append("回答重复度偏高")
        return Generation(
            text=text,
            latency_ms=round(latency, 1),
            generated_chars=len(text),
            chars_per_second=round(len(text) / max(latency / 1000, 1e-9), 1),
            warnings=warnings,
        )


def _repeat_ratio(text: str) -> float:
    """字符 bigram 的重复比例，用于发现小模型复读。"""
    if len(text) < 2:
        return 0.0
    grams = [text[i:i + 2] for i in range(len(text) - 1)]
    return 1.0 - len(set(grams)) / len(grams)
