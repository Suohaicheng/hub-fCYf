"""内置工具集合。"""

from __future__ import annotations

from . import calculator, clock, units
from .registry import Tool, ToolError, ToolRegistry, validate_arguments

REGISTRY = ToolRegistry([calculator.TOOL, clock.TOOL, units.TOOL])

__all__ = ["REGISTRY", "Tool", "ToolError", "ToolRegistry", "validate_arguments"]
