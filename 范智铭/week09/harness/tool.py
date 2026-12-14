"""
Tool 基类 + ToolRegistry 工具注册表
"""
from typing import Optional


class Tool:
    """
    工具基类 —— 所有外部工具都继承此类。

    子类需要定义类属性:
        name (str):        工具名，大模型通过它来调用
        description (str): 工具描述，告诉大模型什么时候用这个工具
        parameters (dict): JSON Schema 格式的参数定义

    子类需要实现:
        run(**kwargs) -> str: 执行工具并返回字符串结果
    """

    name: str = ""
    description: str = ""
    parameters: dict = {"type": "object", "properties": {}}

    def run(self, **kwargs) -> str:
        raise NotImplementedError("子类必须实现 run 方法")

    def to_schema(self) -> dict:
        """转成大模型 API 能理解的 function schema 格式"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表：管理所有可用工具"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        """注册一个工具"""
        if not tool.name:
            raise ValueError("工具必须有 name 属性")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        """按名称获取工具，找不到返回 None"""
        return self._tools.get(name)

    def get_schemas(self) -> list[dict]:
        """返回所有工具的 function schema 列表，传给大模型"""
        return [tool.to_schema() for tool in self._tools.values()]

    def list_tools(self) -> list[str]:
        """列出所有已注册的工具名"""
        return list(self._tools.keys())
