"""第 7 周事件模型与事件类型查询。"""

import sys
import threading
from pathlib import Path

from agent_app.tool_result import failure, success

ROOT = Path(__file__).resolve().parents[2]
WEEK07 = ROOT.parents[1] / "week07"
DIY = WEEK07 / "diyCode"
_lock = threading.Lock()
_predictors = {}
_schema = None


def _legacy():
    # week07 的推理模块依赖顶层 bert、common 包；本项目不创建同名包。
    if str(DIY) not in sys.path:
        sys.path.insert(0, str(DIY))
    from common.event_data import schema_at
    return schema_at


def prepare_model_imports():
    """在 MCP 事件循环启动前导入推理依赖，避免首次调用阻塞。"""
    _legacy()
    from bert.predict import BertPredictor  # noqa: F401


def _get_schema():
    global _schema
    if _schema is None:
        _schema = _legacy()()
    return _schema


def extract_events(text: str, decoder: str = "linear"):
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError("text 必须为 1～2000 字的公告原文")
    if decoder not in {"linear", "crf"}:
        raise ValueError("decoder 只能是 linear 或 crf")
    with _lock:
        if decoder not in _predictors:
            _legacy()
            from bert.predict import BertPredictor
            _predictors[decoder] = BertPredictor(decoder)
        events, warnings = _predictors[decoder].extract(text, _get_schema())
    return success({"events": events, "warnings": warnings,
                "needs_review": bool(warnings) or not events,
                "note": "模型基于句级单事件训练；抽取结果不是事实核验，也没有完整事件置信度"},
               f"week07/diyCode/outputs/bert_{decoder}.pt")


def get_event_schema(event_type: str = ""):
    schema = _get_schema()
    if event_type:
        if event_type not in schema:
            return failure("empty", f"没有事件类型 {event_type}；可用类型：{', '.join(schema)}")
        data = {event_type: schema[event_type]}
    else:
        data = {key: roles for key, roles in schema.items()}
    return success({"event_types": data}, "week07/code/data/processed/event_schema.json")


