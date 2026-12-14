"""配置：所有可变的东西都走环境变量，代码里不出现密钥与私有地址。

环境变量一览：
  LLM_API_KEY / DEEPSEEK_API_KEY   必填，二选一
  LLM_BASE_URL                     默认 https://api.deepseek.com
  LLM_MODEL                        默认 deepseek-flash
  MESSAGE_STYLE                    工具消息档位 terse / plain / full（默认 full）
  FIT_FAIL_INJECT                  失败注入，如 "daily:exec_error,food:timeout"
  FIT_MOCK                         设为 1 时工具走离线回放（不读真实记录的过滤逻辑）
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent.parent      # 项目根（作业/）
DATA_FILE = ROOT / "data" / "records.json"         # 本地数据
OUTPUT_DIR = ROOT / "outputs"                      # 运行产物

# ---------------------------------------------------------------- 模型
DEFAULT_MODEL = "deepseek-flash"


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段暴露，而不是在调用处变成难懂的 401。"""


def api_key() -> str:
    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise LLMConfigError(
            "未配置 API Key。请先 export DEEPSEEK_API_KEY=... 或 LLM_API_KEY=..."
        )
    return key.strip()


def base_url() -> str:
    return os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()


def model() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def env_flag(name: str) -> bool:
    """环境变量 → 布尔：只有 1/true/yes/on 算开启。"""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}
