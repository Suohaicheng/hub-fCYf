"""OpenAI 兼容模型客户端；启动时读取项目根目录的 .env。"""
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


def model_name():
    return os.getenv("LLM_MODEL", "deepseek-chat")


def chat(messages, tools=None):
    from openai import OpenAI

    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("请在 codeV2/.env 中填写 LLM_API_KEY，或设置同名环境变量")
    client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"), timeout=60)
    kwargs = {"model": model_name(), "messages": messages, "temperature": 0}
    if tools:
        kwargs.update(tools=tools, tool_choice="auto")
    response = client.chat.completions.create(**kwargs)
    usage = response.usage
    return response.choices[0].message, {
        "prompt": getattr(usage, "prompt_tokens", 0) or 0,
        "completion": getattr(usage, "completion_tokens", 0) or 0,
    }
