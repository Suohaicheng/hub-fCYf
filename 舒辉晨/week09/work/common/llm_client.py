"""
OpenAI 兼容的对话客户端（只依赖 requests，不绑 SDK）。

为什么不用 openai SDK：
  这一层真正要做的事只有一件——把 messages 发出去，把 tool_calls 拿回来。
  直接打 /chat/completions，报文字段一目了然，SDK 升版本也不会让
  「模型到底返回了什么」变成黑盒。换 DeepSeek / 本地 vLLM / 任意网关，
  只需要改 LLM_BASE_URL 与 LLM_MODEL。

环境变量（不写死任何 key）：
  LLM_API_KEY       必填，也接受 DEEPSEEK_API_KEY / OPENAI_API_KEY
  LLM_BASE_URL      默认 https://api.deepseek.com
  LLM_MODEL         默认 deepseek-chat
  LLM_EXTRA_HEADERS 可选，JSON 形式，给需要额外鉴权头的网关
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import requests


class LLMConfigError(RuntimeError):
    """没配 Key / 配错了。调用方要给出「去设哪个环境变量」，而不是抛栈。"""


class LLMRequestError(RuntimeError):
    """请求层面的失败：HTTP 4xx/5xx、返回不是 JSON、结构不符。"""


@dataclass
class ToolCall:
    """模型要求执行的一次工具调用。arguments 保持原始字符串，不在这里解析。"""

    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    raw: Optional[dict] = None


def config() -> dict:
    key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    base = (os.getenv("LLM_BASE_URL") or "https://api.deepseek.com").strip().rstrip("/")
    model = (os.getenv("LLM_MODEL") or "deepseek-chat").strip()

    headers: dict[str, str] = {}
    raw_headers = (os.getenv("LLM_EXTRA_HEADERS") or "").strip()
    if raw_headers:
        try:
            parsed = json.loads(raw_headers)
            if isinstance(parsed, dict):
                headers = {str(k): str(v) for k, v in parsed.items()}
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{e}") from e

    if not key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（DeepSeek 也可用 DEEPSEEK_API_KEY）。"
        )
    return {"api_key": key, "base_url": base, "model": model, "headers": headers}


def is_configured() -> bool:
    try:
        config()
        return True
    except LLMConfigError:
        return False


def endpoint() -> str:
    """拼出 chat/completions 地址：兼容 base_url 已带 /v1 与不带 /v1 两种情况。"""
    base = config()["base_url"]
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _parse(data: dict, model: str) -> Reply:
    choices = data.get("choices") or []
    if not choices:
        raise LLMRequestError(f"模型返回里没有 choices：{str(data)[:300]}")

    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):  # 少数网关把 content 返回成分段数组
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )

    calls: list[ToolCall] = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        calls.append(
            ToolCall(
                id=str(tc.get("id") or f"call_{model}_{i}"),
                name=str(fn.get("name") or ""),
                arguments=str(fn.get("arguments") or "{}"),
            )
        )

    usage_raw = data.get("usage") or {}
    usage = {
        "prompt": int(usage_raw.get("prompt_tokens") or 0),
        "completion": int(usage_raw.get("completion_tokens") or 0),
        "total": int(usage_raw.get("total_tokens") or 0),
    }
    return Reply(content=content.strip(), tool_calls=calls, usage=usage, raw=data)


def chat(
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    *,
    temperature: float = 0.0,
    timeout: float = 90.0,
    retries: int = 2,
) -> Reply:
    """
    发一次对话请求。失败重试只针对「网络抖动 / 5xx」，
    4xx（Key 错、参数不合法、余额不足）立刻抛——重试只会把错误拖长。
    """
    cfg = config()
    payload: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {cfg['api_key']}"}
    headers.update(cfg["headers"])

    url = endpoint()
    last_error: Optional[Exception] = None

    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        except requests.Timeout as e:
            last_error = e
            if attempt < retries:
                time.sleep(1.0 + attempt)
                continue
            raise LLMRequestError(f"请求超时（{timeout:.0f}s）：{url}") from e
        except requests.RequestException as e:
            last_error = e
            if attempt < retries:
                time.sleep(1.0 + attempt)
                continue
            raise LLMRequestError(f"无法连接模型服务：{type(e).__name__}: {e}") from e

        if resp.status_code >= 500 and attempt < retries:
            last_error = LLMRequestError(f"HTTP {resp.status_code}")
            time.sleep(1.0 + attempt)
            continue

        if resp.status_code >= 400:
            raise LLMRequestError(
                f"模型服务返回 HTTP {resp.status_code}：{resp.text[:400]}"
            )

        try:
            data = resp.json()
        except ValueError as e:
            raise LLMRequestError(f"模型返回不是 JSON：{resp.text[:300]}") from e

        return _parse(data, cfg["model"])

    raise LLMRequestError(f"重试 {retries} 次仍失败：{last_error}")
