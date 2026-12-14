import unittest

from toolcall.tools.registry import ToolError
from toolcall.tools.units import convert


class UnitConvertTest(unittest.TestCase):
    def test_length(self):
        result = convert(5, "公里", "英里")
        self.assertAlmostEqual(result.data["result"], 3.106855961, places=6)
        self.assertIn("公里", result.content)
        self.assertIn("英里", result.content)

    def test_temperature(self):
        self.assertAlmostEqual(convert(30, "摄氏度", "华氏度").data["result"], 86.0)
        self.assertAlmostEqual(convert(-40, "摄氏度", "华氏度").data["result"], -40.0)
        self.assertAlmostEqual(convert(0, "开尔文", "摄氏度").data["result"], -273.15)

    def test_binary_data_units(self):
        result = convert(1, "GB", "MB")
        self.assertEqual(result.data["result"], 1024)
        self.assertIn("1024", result.content)

    def test_time_and_speed(self):
        self.assertEqual(convert(2, "小时", "分钟").data["result"], 120)
        self.assertAlmostEqual(convert(1, "m/s", "km/h").data["result"], 3.6, places=6)

    def test_aliases_are_case_insensitive(self):
        self.assertAlmostEqual(convert(1, "KM", "MI").data["result"], 0.6213711922, places=6)
        self.assertAlmostEqual(convert(100, "C", "F").data["result"], 212.0)

    def test_cross_category_is_explained(self):
        with self.assertRaises(ToolError) as ctx:
            convert(100, "米", "千克")
        message = str(ctx.exception)
        self.assertIn("单位不匹配", message)
        self.assertIn("长度", message)
        self.assertIn("质量", message)

    def test_unknown_unit_lists_supported(self):
        with self.assertRaises(ToolError) as ctx:
            convert(1, "光年", "公里")
        self.assertIn("不认识单位", str(ctx.exception))
        self.assertIn("长度", str(ctx.exception))

    def test_negative_non_temperature_is_rejected(self):
        with self.assertRaises(ToolError):
            convert(-5, "米", "英尺")

    def test_area_units_are_rejected_instead_of_silently_wrong(self):
        with self.assertRaises(ToolError) as ctx:
            convert(1, "平方米", "平方英尺")
        self.assertIn("暂不支持面积/体积", str(ctx.exception))

    def test_below_absolute_zero_is_rejected(self):
        with self.assertRaises(ToolError):
            convert(-300, "摄氏度", "开尔文")

    def test_missing_required_arguments_are_caught_by_registry(self):
        from toolcall.tools import REGISTRY

        result = REGISTRY.call("unit_convert", {"value": 5, "from_unit": "公里"})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_type, "bad_arguments")
        self.assertIn("to_unit", result.content)


if __name__ == "__main__":
    unittest.main()
