# -*- coding: utf-8 -*-
"""工具协议：每个工具都暴露 JSON 可描述的入参，Agent 只通过注册表调用。"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    returns: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ToolResult:
    ok: bool
    content: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class Tool(ABC):
    """最小工具接口：同步执行、返回可序列化结果。"""

    @property
    @abstractmethod
    def spec(self) -> ToolSpec:
        raise NotImplementedError

    @abstractmethod
    def _run(self, **kwargs) -> ToolResult:
        raise NotImplementedError

    def run(self, **kwargs) -> ToolResult:
        t0 = time.perf_counter()
        try:
            result = self._run(**kwargs)
        except Exception as exc:  # 工具故障不能击穿 Agent 循环
            result = ToolResult(
                ok=False,
                content="",
                data={},
                error=f"{type(exc).__name__}: {exc}",
            )
        result.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return result

    def describe(self) -> dict:
        return self.spec.to_dict()


class ToolRegistry:
    def __init__(self, tools: Optional[List[Tool]] = None):
        self._tools: Dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> "ToolRegistry":
        name = tool.spec.name
        if not name or name in self._tools:
            raise ValueError(f"工具名重复或为空：{name!r}")
        self._tools[name] = tool
        return self

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未注册的工具：{name}")
        return self._tools[name]

    def names(self) -> List[str]:
        return list(self._tools)

    def specs(self) -> List[dict]:
        return [tool.describe() for tool in self._tools.values()]

    def execute(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        try:
            tool = self.get(name)
        except KeyError as exc:
            return ToolResult(ok=False, content="", error=str(exc))
        if not isinstance(arguments, dict):
            return ToolResult(ok=False, content="", error="工具参数必须是 JSON 对象")
        # 校验必填参数，给规划器一个可读的错误，而不是 Python TypeError。
        required = (tool.spec.parameters.get("required") or [])
        missing = [key for key in required if key not in arguments]
        if missing:
            return ToolResult(
                ok=False, content="",
                error=f"缺少必填参数：{', '.join(missing)}",
            )
        return tool.run(**arguments)
