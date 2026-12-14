"""
工具层单元测试：不需要模型、不需要网络（天气与汇率除外）。

跑法：
  cd work
  "D:/sdk/miniconda3/envs/py312/python.exe" -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import registry  # noqa: E402
from tools.calc import calculate  # noqa: E402
from tools.clock import get_current_time  # noqa: E402
from tools.todo import manage_todos  # noqa: E402
from tools.units import convert_unit  # noqa: E402


class CalcTest(unittest.TestCase):
    def test_basic(self):
        r = calculate("2+3*4")
        self.assertTrue(r["ok"])
        self.assertIn("14", r["content"])

    def test_functions_and_power(self):
        self.assertIn("4", calculate("sqrt(16)")["content"])
        self.assertIn("8", calculate("2**3")["content"])
        self.assertIn("3.14159", calculate("round(pi,5)")["content"])

    def test_unary_and_alias(self):
        r = calculate("-(3+4)")
        self.assertTrue(r["ok"])
        self.assertIn("-7", r["content"])
        # 模型常把 × ÷ ^ 当乘除乘方用，必须兜住
        self.assertIn("12", calculate("3×4")["content"])
        self.assertIn("8", calculate("2^3")["content"])

    def test_reject_code_injection(self):
        r = calculate("__import__('os').system('echo hi')")
        self.assertFalse(r["ok"])
        self.assertIn("参数错误", r["content"])

    def test_reject_attribute(self):
        self.assertFalse(calculate("().__class__")["ok"])
        self.assertFalse(calculate("open('/etc/passwd')")["ok"])

    def test_division_by_zero_is_error_not_crash(self):
        r = calculate("1/0")
        self.assertFalse(r["ok"])
        self.assertEqual(r["error_type"], "exec_error")
        self.assertIn("除数为 0", r["content"])

    def test_empty_expression(self):
        r = calculate("   ")
        self.assertFalse(r["ok"])
        self.assertIn("参数错误", r["content"])


class UnitTest(unittest.TestCase):
    def test_length(self):
        r = convert_unit(5, "km", "mi")
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["data"]["result"], 3.106855, places=5)

    def test_temperature(self):
        self.assertAlmostEqual(convert_unit(100, "C", "F")["data"]["result"], 212.0, places=6)
        self.assertAlmostEqual(convert_unit(32, "F", "C")["data"]["result"], 0.0, places=6)
        self.assertAlmostEqual(convert_unit(0, "C", "K")["data"]["result"], 273.15, places=6)

    def test_chinese_alias(self):
        r = convert_unit(1, "公里", "英里")
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["data"]["result"], 0.621371, places=5)

    def test_data_size(self):
        self.assertAlmostEqual(convert_unit(1, "GB", "MB")["data"]["result"], 1024.0)

    def test_category_mismatch(self):
        r = convert_unit(1, "kg", "km")
        self.assertFalse(r["ok"])
        self.assertIn("量纲", r["content"])

    def test_unknown_unit_has_hint(self):
        r = convert_unit(1, "parsec", "km")
        self.assertFalse(r["ok"])
        self.assertIn("参数错误", r["content"])


class ClockTest(unittest.TestCase):
    def test_default_zone(self):
        r = get_current_time()
        self.assertTrue(r["ok"])
        self.assertIn("Asia/Shanghai", r["content"])
        self.assertEqual(r["data"]["weekday"], "星期" + "一二三四五六日"[datetime.now().weekday()])

    def test_offset_one_day(self):
        today = datetime.now().date()
        r = get_current_time("Asia/Shanghai", 1)
        self.assertTrue(r["ok"])
        self.assertEqual(r["data"]["date"], (today + timedelta(days=1)).isoformat())

    def test_chinese_alias(self):
        self.assertTrue(get_current_time("北京时间")["ok"])

    def test_bad_zone(self):
        r = get_current_time("Mars/Olympus")
        self.assertFalse(r["ok"])
        self.assertIn("参数错误", r["content"])

    def test_bad_offset(self):
        r = get_current_time("Asia/Shanghai", "明天")
        self.assertFalse(r["ok"])
        self.assertIn("offset_days", r["content"])


class TodoTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("TODOS_FILE")
        os.environ["TODOS_FILE"] = str(Path(self._tmp.name) / "todos.json")

    def tearDown(self):
        if self._old is None:
            os.environ.pop("TODOS_FILE", None)
        else:
            os.environ["TODOS_FILE"] = self._old
        self._tmp.cleanup()

    def test_empty_list_is_empty_not_error(self):
        r = manage_todos("list")
        self.assertFalse(r["ok"])
        self.assertEqual(r["error_type"], "empty")
        self.assertIn("不要用记忆", r["content"])

    def test_add_list_done_remove(self):
        added = manage_todos("add", text="买牛奶", due="2026-12-12")
        self.assertTrue(added["ok"])
        todo_id = added["data"]["item"]["id"]
        self.assertEqual(todo_id, 1)

        listed = manage_todos("list", status="open")
        self.assertTrue(listed["ok"])
        self.assertIn("买牛奶", listed["content"])
        self.assertIn("[ ] #1", listed["content"])

        done = manage_todos("done", todo_id=todo_id)
        self.assertTrue(done["ok"])
        self.assertIn("[x] #1", done["content"])

        # 已完成的条目不该出现在 open 视图里
        self.assertFalse(manage_todos("list", status="open")["ok"])
        self.assertTrue(manage_todos("list", status="done")["ok"])

        removed = manage_todos("remove", todo_id=todo_id)
        self.assertTrue(removed["ok"])
        self.assertIn("已删除", removed["content"])

    def test_missing_id_reports_existing_ids(self):
        manage_todos("add", text="a")
        r = manage_todos("done", todo_id=99)
        self.assertFalse(r["ok"])
        self.assertEqual(r["error_type"], "empty")
        self.assertIn("#1", r["content"])

    def test_add_requires_text(self):
        r = manage_todos("add", text="   ")
        self.assertFalse(r["ok"])
        self.assertIn("参数错误", r["content"])

    def test_bad_due_date(self):
        r = manage_todos("add", text="a", due="2026/12/12")
        self.assertFalse(r["ok"])
        self.assertIn("YYYY-MM-DD", r["content"])

    def test_clear_needs_confirm(self):
        manage_todos("add", text="a")
        r = manage_todos("clear")
        self.assertFalse(r["ok"])
        self.assertIn("confirm", r["content"])
        self.assertTrue(manage_todos("clear", confirm=True)["ok"])

    def test_bad_action(self):
        r = manage_todos("delete_all")
        self.assertFalse(r["ok"])
        self.assertIn("add", r["content"])
        self.assertIn("clear", r["content"])


class RegistryTest(unittest.TestCase):
    def test_unknown_tool(self):
        r = registry.dispatch("no_such_tool", {})
        self.assertFalse(r["ok"])
        self.assertIn("工具不存在", r["content"])

    def test_unexpected_arg_is_param_error(self):
        r = registry.dispatch("calculate", {"expression": "1+1", "unit": "km"})
        self.assertFalse(r["ok"])
        self.assertIn("参数错误", r["content"])
        self.assertIn("expression", r["content"])

    def test_dispatch_never_raises(self):
        for name in registry.TOOL_NAMES:
            r = registry.dispatch(name, {"__bad__": 1})
            self.assertIsInstance(r, dict)
            self.assertIn("content", r)

    def test_schema_shape(self):
        specs = registry.get_specs()
        self.assertEqual(len(specs), 6)
        for spec in specs:
            fn = spec["function"]
            self.assertTrue(fn["name"])
            self.assertTrue(fn["description"])
            self.assertEqual(fn["parameters"]["type"], "object")


class MessageStyleTest(unittest.TestCase):
    def test_terse_is_shorter_and_silent_about_next_step(self):
        old = os.environ.get("MESSAGE_STYLE")
        try:
            os.environ["MESSAGE_STYLE"] = "terse"
            from tools.messages import empty_block

            terse = empty_block("测试", "某个东西", ["原因"], ["下一步"])
            self.assertEqual(terse, "【测试】查询失败")
            self.assertNotIn("下一步", terse)
        finally:
            if old is None:
                os.environ.pop("MESSAGE_STYLE", None)
            else:
                os.environ["MESSAGE_STYLE"] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
