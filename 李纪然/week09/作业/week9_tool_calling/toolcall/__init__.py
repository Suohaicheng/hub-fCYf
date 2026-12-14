"""week9_tool_calling：自定义工具 + 大模型 Function Calling 的最小完整实现。"""

from __future__ import annotations

from .agent import Agent
from .tools import REGISTRY, ToolRegistry
from .types import Step, ToolCall, ToolResult, Trajectory

__version__ = "1.0.0"

__all__ = [
    "Agent",
    "REGISTRY",
    "ToolRegistry",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Step",
    "Trajectory",
]
