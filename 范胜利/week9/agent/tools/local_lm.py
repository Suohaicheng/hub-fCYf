# -*- coding: utf-8 -*-
"""把往期作业训练好的 SFT 小模型包装成 Agent 可调用的工具。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..model.runtime import DEFAULT_CKPT, LocalChatModel, ModelUnavailable
from .base import Tool, ToolResult, ToolSpec


class LocalLMTool(Tool):
    def __init__(self, checkpoint: str | Path = DEFAULT_CKPT, device: str = "auto",
                 max_new: int = 96):
        self.checkpoint = str(checkpoint)
        self.device = device
        self.max_new = max_new

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="local_lm",
            description=(
                "调用第 5 周作业训练好的 284 万参数字符级 SFT 小模型生成中文回答。"
                "适合开放问答、解释、改写、起标题、文本创作；不擅长精确计算、"
                "实时事实和长链条推理。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "给模型的完整中文指令，应自包含、简短明确",
                    },
                    "max_new": {
                        "type": "integer",
                        "description": "最多生成字符数，1~256，默认 96",
                        "default": 96,
                    },
                    "temperature": {
                        "type": "number",
                        "description": "0 为贪心解码；0.5~0.9 更随机",
                        "default": 0.0,
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "采样时的候选数，0 表示不限制",
                        "default": 0,
                    },
                    "rep_penalty": {
                        "type": "number",
                        "description": "重复惩罚，1.0~2.0，默认 1.3",
                        "default": 1.3,
                    },
                },
                "required": ["instruction"],
            },
            returns="模型生成的文本、耗时与质量提示",
        )

    def _run(self, instruction: str, max_new: Optional[int] = None,
             temperature: float = 0.0, top_k: int = 0,
             rep_penalty: float = 1.3) -> ToolResult:
        instruction = str(instruction or "").strip()
        if not instruction:
            return ToolResult(ok=False, content="", error="instruction 不能为空")

        try:
            model = LocalChatModel.get(
                self.checkpoint, self.device, self.max_new
            )
            first = model.generate(
                instruction,
                max_new=max_new if max_new is not None else self.max_new,
                temperature=temperature,
                top_k=top_k,
                rep_penalty=rep_penalty,
            )
        except ModelUnavailable as exc:
            return ToolResult(
                ok=False, content="",
                error=f"往期模型暂不可用：{exc}",
                data={"hint": "运行 `pip install -r requirements.txt` 后重试"},
            )
        except Exception as exc:  # 推理错误也要变成可读观察
            return ToolResult(
                ok=False, content="",
                error=f"模型推理失败：{type(exc).__name__}: {exc}",
            )

        answer = first.text
        attempts = 1
        warnings = list(first.warnings)
        total_ms = first.latency_ms
        total_chars = first.generated_chars

        # 只做一次“自检重试”：空回答或明显复读时换采样参数再试。
        if not answer or _repeat_ratio(answer) > 0.55:
            attempts = 2
            try:
                second = model.generate(
                    instruction,
                    max_new=max_new if max_new is not None else self.max_new,
                    temperature=max(0.65, float(temperature)),
                    top_k=40,
                    rep_penalty=max(1.5, float(rep_penalty)),
                )
                total_ms += second.latency_ms
                total_chars += second.generated_chars
                if _quality(answer) <= _quality(second.text):
                    answer = second.text
                    warnings = list(second.warnings)
            except Exception as exc:
                warnings.append(f"重试失败：{type(exc).__name__}")

        answer = _clean(answer)
        if not answer:
            return ToolResult(
                ok=False,
                content="",
                error="模型没有生成有效内容（可能是问题超出训练分布）",
                data={
                    "attempts": attempts,
                    "latency_ms": round(total_ms, 1),
                    "warnings": warnings,
                },
            )

        info = model.info.to_dict() if model.info else {}
        quality = "ok"
        if _repeat_ratio(answer) > 0.55:
            quality = "repetitive"
        warnings.append("小模型生成，事实与推理能力有限")
        return ToolResult(
            ok=True,
            content=answer,
            data={
                "answer": answer,
                "attempts": attempts,
                "latency_ms": round(total_ms, 1),
                "generated_chars": total_chars,
                "chars_per_second": round(
                    total_chars / max(total_ms / 1000, 1e-9), 1
                ),
                "quality": quality,
                "warnings": warnings,
                "model": info,
            },
        )

    def health(self) -> dict:
        return LocalChatModel.get(
            self.checkpoint, self.device, self.max_new
        ).health()


def _clean(text: str) -> str:
    text = (text or "").strip()
    for token in ("<|end|>", "<|assistant|>", "<|user|>", "<pad>"):
        text = text.replace(token, "")
    text = text.strip()
    return text[:500]


def _repeat_ratio(text: str) -> float:
    if len(text) < 2:
        return 0.0
    grams = [text[i:i + 2] for i in range(len(text) - 1)]
    return 1.0 - len(set(grams)) / len(grams)


def _quality(text: str) -> float:
    """粗排：长度适中、重复少、以句末标点收尾的候选更好。"""
    if not text:
        return -1.0
    length_score = min(len(text), 120) / 120
    repeat_penalty = _repeat_ratio(text) * 1.5
    ending = 0.1 if text.endswith(("。", "！", "？", "；", ".", "!", "?")) else 0.0
    return length_score - repeat_penalty + ending
