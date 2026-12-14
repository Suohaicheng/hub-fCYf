"""
HTTP 公共设施：超时、重试、连接复用、把各种异常归一成两种失败类型。

为什么要单独一层：
  三个联网工具（天气、汇率）如果各写一份 requests 调用，
  失败处理就会各写一遍、各错一遍。统一到一处之后，
  「超时」和「接口出错」只有一种定义，评测和前端才能稳定识别。

一个实测过的坑：接口会主动断开空闲连接，复用的正是那条死 socket，
  重试还是失败。所以重试前先把整个连接池重建。
"""

from typing import Optional

import requests

DEFAULT_TIMEOUT = 8.0
DEFAULT_RETRIES = 2

_SESSION = requests.Session()
_SESSION.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Connection": "keep-alive",
    }
)


class ToolError(Exception):
    """统一的工具层异常。kind 只有 timeout / exec_error 两种。"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def _reset_session() -> None:
    global _SESSION
    try:
        _SESSION.close()
    except Exception:
        pass
    _SESSION = requests.Session()
    _SESSION.headers.update({"Connection": "keep-alive"})


def get_json(
    url: str,
    params: Optional[dict] = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
    headers: Optional[dict] = None,
) -> dict:
    """GET 一个 JSON。失败一律抛 ToolError，调用方据此决定措辞（不抛裸异常）。"""
    last: Optional[ToolError] = None

    for attempt in range(retries + 1):
        try:
            resp = _SESSION.get(url, params=params, timeout=timeout, headers=headers)
        except requests.Timeout:
            last = ToolError("timeout", f"接口 {timeout:.1f}s 内没有响应")
        except requests.RequestException as e:
            last = ToolError("exec_error", f"连接失败：{type(e).__name__}")
        else:
            if resp.status_code == 404:
                # 404 是「没有这个资源」，由调用方转成 empty，不当成故障
                raise ToolError("empty", "接口返回 404，没有找到对应资源")
            if resp.status_code >= 500:
                last = ToolError("exec_error", f"接口返回 HTTP {resp.status_code}")
            elif resp.status_code >= 400:
                raise ToolError("exec_error", f"接口返回 HTTP {resp.status_code}")
            else:
                try:
                    return resp.json()
                except ValueError as e:
                    raise ToolError("exec_error", "接口返回的不是 JSON") from e

        if attempt < retries:
            _reset_session()

    raise last or ToolError("exec_error", "未知错误")
