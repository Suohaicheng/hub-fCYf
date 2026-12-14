# -*- coding: utf-8 -*-
"""文本统计工具：字数、中文字符、英文词、句子与高频字。"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .base import Tool, ToolResult, ToolSpec


class TextStatsTool(Tool):
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="text_stats",
            description=(
                "统计一段文本的字数、去空白字符数、中文字符数、英文单词数、"
                "句子数、行数与高频字符。适合“多少字/统计/词频”类请求。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "需要统计的原文"}
                },
                "required": ["text"],
            },
            returns="结构化统计数字与可读摘要",
        )

    def _run(self, text: str) -> ToolResult:
        text = str(text or "")
        if not text.strip():
            return ToolResult(ok=False, content="", error="文本为空，无法统计")

        total = len(text)
        no_space = len(re.sub(r"\s", "", text))
        chinese = sum(1 for ch in text if _is_cjk(ch))
        latin_words = len(re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", text))
        digits = sum(1 for ch in text if ch.isdigit())
        punctuation = sum(
            1 for ch in text
            if unicodedata.category(ch).startswith("P")
        )
        lines = text.count("\n") + 1 if text else 0
        sentences = len([s for s in re.split(r"[。！？!?；;]+", text) if s.strip()])
        content_chars = [
            ch.lower() for ch in text
            if not ch.isspace() and not unicodedata.category(ch).startswith("P")
        ]
        unique = len(set(content_chars))
        top = Counter(content_chars).most_common(5)
        repeat_ratio = round(1 - unique / max(1, len(content_chars)), 4)

        data = {
            "total_chars": total,
            "chars_no_space": no_space,
            "chinese_chars": chinese,
            "latin_words": latin_words,
            "digits": digits,
            "punctuation": punctuation,
            "lines": lines,
            "sentences": sentences,
            "unique_content_chars": unique,
            "repeat_ratio": repeat_ratio,
            "top_chars": [{"char": c, "count": n} for c, n in top],
        }
        top_text = "、".join(f"“{c}”×{n}" for c, n in top) or "无"
        content = (
            f"共 **{total}** 个字符（去空白 **{no_space}**），其中中文 **{chinese}** 字、"
            f"英文单词 **{latin_words}** 个、数字 **{digits}** 个；"
            f"{lines} 行、{sentences} 句。高频字符：{top_text}。"
        )
        return ToolResult(ok=True, content=content, data=data)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )
