"""
LLM 客户端 —— 封装 DeepSeek 的 OpenAI 兼容 API 调用
"""
import requests
from typing import Optional


class LLMClient:
    """
    大模型客户端，使用 OpenAI 兼容的 /chat/completions 接口。
    DeepSeek / 豆包 / 本地 vLLM 等都兼容这个格式。
    """

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.endpoint = f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
    ) -> dict:
        """
        发送 chat 请求，返回大模型的完整 message dict。

        Args:
            messages: 消息历史，每条形如 {"role": "...", "content": "..."}
            tools:    可选，工具 schema 列表。传了之后大模型可能返回 tool_calls

        Returns:
            response["choices"][0]["message"]
            - 正常回答时: {"content": "..."}
            - 调用工具时: {"tool_calls": [...], "content": None}
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
        }
        if tools:
            payload["tools"] = tools

        resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()  # HTTP 4xx/5xx 直接抛异常
        data = resp.json()

        return data["choices"][0]["message"]
