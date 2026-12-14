"""OpenAI 兼容的 Chat Completions 客户端（纯标准库）。

不依赖 openai SDK 的原因
------------------------
作业要在任何一台装了 Python 的机器上跑起来。这个客户端只做一件事：
POST /chat/completions，返回 message 和 usage。少一个第三方依赖，
就少一类“装不上包”的课堂事故。

任何 OpenAI 兼容服务都能接：
  - DeepSeek     https://api.deepseek.com
  - OpenAI       https://api.openai.com/v1
  - vLLM         http://127.0.0.1:8000/v1
  - Ollama       http://127.0.0.1:11434/v1
  - 自己微调的模型，只要用 vLLM / SGLang 起一个 OpenAI 兼容服务即可
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


class LLMConfigError(RuntimeError):
    """缺配置时在启动阶段就报错，而不是在请求处变成一个难懂的 401。"""


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_api_key() -> str:
    for name in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise LLMConfigError(
        "没有找到 API Key。请设置 LLM_API_KEY（也接受 DEEPSEEK_API_KEY / OPENAI_API_KEY），"
        "例如：export LLM_API_KEY=sk-xxxx；如果只想离线演示，请加 --offline。"
    )


def _endpoint(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/chat/completions"


class LLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        extra_headers: dict | None = None,
        max_retries: int = 2,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_headers = extra_headers or {}
        self.max_retries = max_retries

    @classmethod
    def from_env(cls, model: str | None = None, base_url: str | None = None) -> "LLMClient":
        extra_headers: dict = {}
        raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
        if raw_headers:
            try:
                extra_headers = json.loads(raw_headers)
            except json.JSONDecodeError as exc:
                raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{exc}") from None
            if not isinstance(extra_headers, dict):
                raise LLMConfigError("LLM_EXTRA_HEADERS 必须是 JSON 对象，例如 {\"X-Key\":\"...\"}。")

        try:
            timeout = float(os.getenv("LLM_TIMEOUT", "60"))
        except ValueError:
            timeout = 60.0
        try:
            max_tokens = int(os.getenv("LLM_MAX_TOKENS", "1024"))
        except ValueError:
            max_tokens = 1024

        return cls(
            api_key=resolve_api_key(),
            base_url=base_url or os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
            model=model or os.getenv("LLM_MODEL", DEFAULT_MODEL),
            timeout=timeout,
            max_tokens=max_tokens,
            extra_headers=extra_headers,
        )

    def _payload(self, messages: list[dict], tools: list[dict] | None) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return payload

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """返回 assistant message（含 tool_calls）和 usage。"""
        payload = self._payload(messages, tools)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }
        headers.update({str(k): str(v) for k, v in self.extra_headers.items()})

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                _endpoint(self.base_url), data=data, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                exc.close()
                # 429 / 5xx 值得重试；401 / 400 重试多少次都一样
                if exc.code not in (429, 500, 502, 503, 504) or attempt >= self.max_retries:
                    raise LLMError(_format_http_error(exc.code, body), status=exc.code, body=body) from None
                last_error = exc
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                reason = getattr(exc, "reason", exc)
                if attempt >= self.max_retries:
                    raise LLMError(
                        f"请求模型失败（{type(exc).__name__}: {reason}）。"
                        f"请检查网络和 LLM_BASE_URL（当前：{self.base_url}）。"
                    ) from None
                last_error = exc
            time.sleep(1.2 * (2 ** attempt))
        else:  # pragma: no cover - 循环内必然 return 或 raise
            raise LLMError(f"请求模型失败：{last_error}")

        try:
            response_data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"模型返回的不是合法 JSON：{exc}；原始内容前 300 字：{raw[:300]}") from None

        choices = response_data.get("choices") or []
        if not choices:
            raise LLMError(f"模型返回中没有 choices：{raw[:300]}")
        message = choices[0].get("message") or {}

        usage_raw = response_data.get("usage") or {}
        usage = {
            "prompt": int(usage_raw.get("prompt_tokens") or 0),
            "completion": int(usage_raw.get("completion_tokens") or 0),
            "total": int(usage_raw.get("total_tokens") or 0),
        }
        return {"message": message, "usage": usage}


def _format_http_error(status: int, body: str) -> str:
    detail = body.strip()
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or detail)
            elif error:
                detail = str(error)
            elif parsed.get("message"):
                detail = str(parsed["message"])
    except json.JSONDecodeError:
        pass
    detail = detail[:500]
    hints = {
        400: "请求格式被拒绝，常见原因是模型不支持工具调用，或 messages 结构不合法。",
        401: "鉴权失败，请检查 LLM_API_KEY。",
        403: "没有访问权限，请检查 Key 或模型名。",
        404: "接口路径或模型名不存在，请检查 LLM_BASE_URL / LLM_MODEL。",
        429: "触发限流，请稍后重试。",
    }
    hint = hints.get(status, "")
    return f"模型接口返回 HTTP {status}：{detail}" + (f"（{hint}）" if hint else "")
