import unittest
from datetime import datetime
from unittest import mock

from toolcall.tools import clock
from toolcall.tools.registry import ToolError


class ClockTest(unittest.TestCase):
    @staticmethod
    def _now(tz):
        return datetime(2025, 1, 2, 3, 4, 5, tzinfo=tz)

    def test_utc_output(self):
        with mock.patch.object(clock, "_clock", side_effect=self._now):
            result = clock.current_time("UTC")
        self.assertIn("2025-01-02 03:04:05", result.content)
        self.assertIn("星期四", result.content)
        self.assertIn("UTC+00:00", result.content)

    def test_city_alias(self):
        with mock.patch.object(clock, "_clock", side_effect=self._now):
            result = clock.current_time("纽约")
        self.assertEqual(result.data["timezone"], "America/New_York")

    def test_fixed_offset(self):
        with mock.patch.object(clock, "_clock", side_effect=self._now):
            result = clock.current_time("UTC+8")
        self.assertIn("UTC+08:00", result.content)

    def test_invalid_timezone(self):
        with self.assertRaises(ToolError) as ctx:
            clock.current_time("火星")
        self.assertIn("无法识别时区", str(ctx.exception))
        self.assertIn("Asia/Shanghai", str(ctx.exception))

    def test_registry_default_argument(self):
        from toolcall.tools import REGISTRY

        with mock.patch.object(clock, "_clock", side_effect=self._now):
            result = REGISTRY.call("get_current_time", {})
        self.assertTrue(result.ok)
        self.assertTrue(result.content.startswith("当前时间："))


if __name__ == "__main__":
    unittest.main()
