"""模型接口层：只请求模型决策，具体运算由 Provider 执行。

LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 从环境变量或当前项目 .env 读取。
兼容 OpenAI 风格的 Chat Completions 接口，切换服务商不需要改 Agent 循环。
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# 已有环境变量优先，.env 仅补充缺失项；配置在导入时读取，修改后需重启服务。
load_dotenv(ROOT / ".env", override=False)


def model_name():
    """返回模型名称；这里只读取配置，不探测远程服务是否支持该模型。"""
    return os.getenv("LLM_MODEL", "deepseek-chat")


def configured():
    """供网页显示密钥配置状态，绝不向浏览器返回密钥内容。"""
    return bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))


def chat(messages, tools):
    """单轮模型请求，返回 (公开消息字典, 本轮 token 用量)。

    messages 包含此前用户问题与工具结果；tools 描述本轮允许模型选择的操作。
    tool_choice='auto' 允许模型选择调用工具或生成最终回答，执行与校验由上层负责。
    """
    from openai import OpenAI

    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("请在 codeV1/.env 填写 LLM_API_KEY，并重启后端服务")
    headers = json.loads(os.getenv("LLM_EXTRA_HEADERS", "{}"))
    # 显式关闭 SDK 自动重试，避免一次模型请求在轨迹之外发生多次网络重试。
    with OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                default_headers=headers, timeout=60, max_retries=0) as client:
        response = client.chat.completions.create(
            model=model_name(), messages=messages, tools=tools, tool_choice="auto", temperature=0,
        )
    # 用量按“每轮”返回；Agent 累加所有轮次，避免只统计最后一次请求。
    usage = response.usage
    return response.choices[0].message.model_dump(exclude_none=True), {
        "prompt": getattr(usage, "prompt_tokens", 0) or 0,
        "completion": getattr(usage, "completion_tokens", 0) or 0,
    }
