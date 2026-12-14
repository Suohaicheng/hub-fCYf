import unittest

from toolcall.tools import REGISTRY
from toolcall.tools.registry import Tool, ToolRegistry, validate_arguments
from toolcall.types import ToolResult


class RegistryTest(unittest.TestCase):
    def test_expected_tools_are_exposed(self):
        self.assertEqual(REGISTRY.names(), ["calculator", "get_current_time", "unit_convert"])
        schema = REGISTRY.openai_schema()
        self.assertEqual(len(schema), 3)
        for spec in schema:
            self.assertEqual(spec["type"], "function")
            self.assertTrue(spec["function"]["description"])
            self.assertEqual(spec["function"]["parameters"]["type"], "object")

    def test_missing_required(self):
        result = REGISTRY.call("calculator", {})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_type, "bad_arguments")
        self.assertIn("expression", result.content)

    def test_wrong_type(self):
        result = REGISTRY.call("calculator", {"expression": 42})
        self.assertFalse(result.ok)
        self.assertIn("应为 string", result.content)

    def test_unknown_parameter(self):
        result = REGISTRY.call("calculator", {"expression": "1+1", "unit": "m"})
        self.assertFalse(result.ok)
        self.assertIn("不认识的参数", result.content)

    def test_non_finite_number_is_rejected(self):
        result = REGISTRY.call("unit_convert", {"value": float("nan"), "from_unit": "米", "to_unit": "英尺"})
        self.assertFalse(result.ok)
        self.assertIn("有限数字", result.content)

    def test_unknown_tool(self):
        result = REGISTRY.call("get_weather", {"city": "北京"})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_type, "unknown_tool")
        self.assertTrue(result.content.startswith("工具调用失败"))
        self.assertIn("calculator", result.content)

    def test_business_error_is_wrapped(self):
        result = REGISTRY.call("calculator", {"expression": "1/0"})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_type, "tool_error")
        self.assertTrue(result.content.startswith("工具调用失败："))

    def test_never_raises_for_unexpected_tool_bug(self):
        def broken(**_kwargs):
            raise RuntimeError("boom")

        registry = ToolRegistry([
            Tool(
                name="broken",
                description="故意坏掉的工具",
                parameters={"type": "object", "properties": {}, "required": []},
                func=broken,
            )
        ])
        result = registry.call("broken", {})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_type, "exec_error")
        self.assertIn("RuntimeError", result.content)

    def test_content_is_truncated(self):
        registry = ToolRegistry([
            Tool(
                name="verbose",
                description="返回超长内容",
                parameters={"type": "object", "properties": {}, "required": []},
                func=lambda: ToolResult(ok=True, content="x" * 7000),
            )
        ], max_content_chars=100)
        result = registry.call("verbose", {})
        self.assertIn("已截断", result.content)
        self.assertLess(len(result.content), 300)

    def test_duplicate_names_rejected(self):
        tool = Tool(
            name="same",
            description="x",
            parameters={"type": "object", "properties": {}},
            func=lambda: ToolResult(ok=True, content="x"),
        )
        with self.assertRaises(ValueError):
            ToolRegistry([tool, tool])

    def test_validate_min_max_and_enum(self):
        spec = {
            "type": "object",
            "properties": {
                "n": {"type": "number", "minimum": 0, "maximum": 10},
                "mode": {"type": "string", "enum": ["a", "b"]},
            },
            "required": ["n"],
        }
        self.assertEqual(validate_arguments(spec, {"n": 5, "mode": "a"}), [])
        errors = validate_arguments(spec, {"n": 11, "mode": "c"})
        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()
