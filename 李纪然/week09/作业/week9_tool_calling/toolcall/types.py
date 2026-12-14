"""核心数据类型：工具结果、工具调用、一步轨迹、一次完整轨迹。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ToolResult:
    """工具执行结果。

    ok=False 时 error_type 必须是下面几种之一，前端/日志靠它区分失败原因：
      - bad_arguments   模型给的参数不合法（可修正后重试）
      - unknown_tool    模型编造了不存在的工具
      - tool_error      工具内部可预期的失败（如除零、单位不匹配）
      - exec_error      工具实现抛了未预期异常
    """

    ok: bool
    content: str
    error_type: str | None = None
    data: Any = None
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ToolCall:
    """模型请求的一次函数调用。arguments 保留原始 JSON 字符串。"""

    id: str
    name: str
    arguments: str


@dataclass
class Step:
    """轨迹里的一步 = 一次工具调用 + 它的观察结果。"""

    index: int
    thought: str
    tool: str
    args: dict
    observation: str
    ok: bool
    error_type: str | None = None
    latency_ms: int = 0
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一次问答的完整可回放记录。"""

    question: str
    backend: str
    model: str
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    stopped_reason: str = "final"  # final | max_steps | llm_error
    duration_ms: int = 0
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})

    def add(self, step: Step) -> None:
        self.steps.append(step)
        for key in ("prompt", "completion", "total"):
            self.usage[key] = self.usage.get(key, 0) + int(step.usage.get(key, 0) or 0)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "backend": self.backend,
            "model": self.model,
            "started_at": self.started_at,
            "stopped_reason": self.stopped_reason,
            "duration_ms": self.duration_ms,
            "usage": self.usage,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
        }

    def to_markdown(self) -> str:
        """给人看的轨迹；课堂演示和作业截图都用这一份。"""
        lines = [
            "# Agent 轨迹",
            "",
            f"- 问题：{self.question}",
            f"- 后端：{self.backend} / {self.model}",
            f"- 时间：{self.started_at}",
            f"- 步数：{len(self.steps)}",
            f"- 用时：{self.duration_ms} ms",
            f"- Token：{self.usage.get('total', 0)}",
            "",
        ]
        for step in self.steps:
            lines.append(f"## 第 {step.index} 步：`{step.tool}`")
            if step.thought:
                lines.append(f"> 模型说明：{step.thought}")
            lines.append("")
            lines.append(f"参数：`{step.args}`")
            lines.append("")
            lines.append(f"观察：{step.observation}")
            lines.append("")
            lines.append(f"状态：{'成功' if step.ok else '失败（' + str(step.error_type) + '）'}"
                         f" · {step.latency_ms} ms")
            lines.append("")
        lines.extend(["## 最终回答", "", self.final_answer or "（空）", ""])
        return "\n".join(lines)
