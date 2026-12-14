import unittest

from toolcall.tools.calculator import calculate, format_number, normalize_expression
from toolcall.tools.registry import ToolError


class CalculatorTest(unittest.TestCase):
    def value(self, expression: str) -> str:
        return calculate(expression).data["result"]

    def test_precedence_and_parentheses(self):
        self.assertEqual(self.value("2+3*4"), "14")
        self.assertEqual(self.value("(2+3)*4"), "20")
        self.assertEqual(self.value("(12.5+3)*4"), "62")
        self.assertEqual(self.value("2**10"), "1024")
        self.assertEqual(self.value("10//3"), "3")
        self.assertEqual(self.value("10%3"), "1")

    def test_float_rounding_is_readable(self):
        self.assertEqual(self.value("0.1+0.2"), "0.3")
        self.assertEqual(self.value("10/3"), "3.33333333333")
        self.assertEqual(format_number(-0.0), "0")

    def test_functions_and_constants(self):
        self.assertEqual(self.value("sqrt(144)+abs(-3)"), "15")
        self.assertEqual(self.value("round(100/7,2)"), "14.29")
        self.assertEqual(self.value("min(3,5,1)"), "1")
        self.assertEqual(self.value("max(3,5,1)"), "5")
        self.assertAlmostEqual(float(self.value("pi*2")), 6.283185307179586, places=10)

    def test_chinese_and_fullwidth_input(self):
        self.assertEqual(self.value("2的10次方"), "1024")
        self.assertEqual(self.value("根号144"), "12")
        self.assertEqual(self.value("（2+3）×4"), "20")
        self.assertEqual(self.value("1,234+5"), "1239")
        self.assertEqual(self.value("2^10"), "1024")
        self.assertEqual(self.value("3乘以4"), "12")

    def test_negative_exponent(self):
        self.assertEqual(self.value("2**-1"), "0.5")

    def test_division_by_zero(self):
        with self.assertRaises(ToolError):
            calculate("1/0")

    def test_sqrt_domain_error(self):
        with self.assertRaises(ToolError):
            calculate("sqrt(-1)")

    def test_injection_is_rejected(self):
        bad = [
            "__import__('os').system('echo hacked')",
            "().__class__",
            "[1,2,3]",
            "lambda: 1",
            "1 if 1 else 2",
            "open('/etc/passwd').read()",
            "a+1",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(ToolError):
                    calculate(expression)

    def test_huge_exponent_is_rejected(self):
        for expression in ["9**9**9", "2**501", "2**100000"]:
            with self.subTest(expression=expression):
                with self.assertRaises(ToolError):
                    calculate(expression)

    def test_too_long_expression(self):
        with self.assertRaises(ToolError):
            calculate("1+" * 120)

    def test_syntax_error_has_actionable_message(self):
        with self.assertRaises(ToolError) as ctx:
            calculate("1+")
        self.assertIn("语法错误", str(ctx.exception))
        self.assertIn("例如", str(ctx.exception))

    def test_normalize(self):
        self.assertEqual(normalize_expression("2 的 10 次方"), "(2**10)")
        self.assertEqual(normalize_expression("30 除以 6"), "30/6")
        self.assertEqual(normalize_expression("1,000+1"), "1000+1")


if __name__ == "__main__":
    unittest.main()
