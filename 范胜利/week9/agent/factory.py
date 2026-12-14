# -*- coding: utf-8 -*-
"""组装 Agent：注册工具、选择规划器、提供健康检查。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

from .core import Agent
from .model.runtime import DEFAULT_CKPT
from .planner import AutoPlanner, RemotePlanner, build_planner
from .tools.base import ToolRegistry
from .tools.calculator import CalculatorTool
from .tools.knowledge import KnowledgeTool
from .tools.local_lm import LocalLMTool
from .tools.text_stats import TextStatsTool


def build_agent(model_path: Optional[str] = None, device: str = "auto",
                planner: str = "auto", max_steps: int = 6) -> Agent:
    checkpoint = Path(model_path).expanduser().resolve() if model_path else DEFAULT_CKPT
    local_lm = LocalLMTool(checkpoint=checkpoint, device=device)

    registry = ToolRegistry([
        local_lm,
        CalculatorTool(),
        TextStatsTool(),
        KnowledgeTool(),
    ])
    planner_obj = build_planner(planner)
    specs = registry.specs()

    # 远程规划器需要工具 schema；AutoPlanner 内部也要拿到同一份。
    target = planner_obj
    if isinstance(target, AutoPlanner):
        target = target.primary
    if isinstance(target, RemotePlanner):
        target.tool_specs = specs
        target.name = "remote-llm"

    agent = Agent(registry, planner_obj, max_steps=max_steps)
    agent.local_lm = local_lm  # 供健康检查/评测复用
    return agent


def health(agent: Agent) -> dict:
    model_health = agent.local_lm.health()
    return {
        "agent": agent.name,
        "planner": getattr(agent.planner, "name", "unknown"),
        "max_steps": agent.max_steps,
        "tools": agent.tools.specs(),
        "model": model_health,
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "status": "ready" if model_health.get("ready") else "degraded",
    }
