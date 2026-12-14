"""统一 LLM 客户端：只依赖 OpenAI 兼容接口。

为什么这一段要单独一层：
  循环里只调 `chat()`，换模型/网关只改环境变量。这样「同一个 harness
  换模型不变行为」这句话才可验证 —— 评测里对照组和实验组必须是同一个客户端。
"""
from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from . import config


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """全局唯一的客户端（单例），避免每轮对话重建连接。"""
    return OpenAI(api_key=config.api_key(), base_url=config.base_url())


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, max_tokens: int = 1024):
    """单次对话调用，返回 (message, usage)。

    temperature 默认 0：这一讲要「同一条轨迹可复现」，
    默认温度会让课堂演示每次都飘，看起来像 bug。
    """
    kwargs = {
        "model": config.model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"     # 调不调用、调哪个，交给模型决定

    resp = get_client().chat.completions.create(**kwargs)

    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
