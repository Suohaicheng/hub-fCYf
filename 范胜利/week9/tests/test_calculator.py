# -*- coding: utf-8 -*-
import unittest

from agent.tools.calculator import CalculatorTool, extract_expression


class CalculatorTests(unittest.TestCase):
    def setUp(self):
        self.tool = CalculatorTool()

    def test_basic_arithmetic(self):
        result = self.tool.run(expression="(12 + 35) / 2")
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.data["value"], 23.5)
        self.assertEqual(result.data["formatted"], "23.5")

    def test_average(self):
        result = self.tool.run(expression="avg(23, 45, 67, 89, 12)")
        self.assertTrue(result.ok, result.error)
        self.assertAlmostEqual(result.data["value"], 47.2)

    def test_std(self):
        result = self.tool.run(expression="std(23, 45, 67, 89, 12)")
        self.assertTrue(result.ok, result.error)
        self.assertAlmostEqual(result.data["value"], 28.174, places=3)

    def test_reject_code_execution(self):
        result = self.tool.run(expression="__import__('os').system('echo hacked')")
        self.assertFalse(result.ok)
        self.assertIn("不支持", result.error)

    def test_division_by_zero(self):
        result = self.tool.run(expression="1 / 0")
        self.assertFalse(result.ok)
        self.assertIn("除数", result.error)

    def test_extract_average(self):
        self.assertEqual(extract_expression("计算 12 和 35 的平均数"), "avg(12, 35)")

    def test_extract_discount(self):
        self.assertEqual(extract_expression("原价 200 元，打 8 折"), "200 * 0.8")

    def test_extract_percent(self):
        self.assertEqual(extract_expression("200 的 15% 是多少"), "pct(200, 15)")

    def test_plain_question_is_not_math(self):
        self.assertIsNone(extract_expression("介绍一下杭州"))


if __name__ == "__main__":
    unittest.main()
