import unittest

from toolcall.agent import Agent
from toolcall.models import ScriptedModel
from toolcall.tools import REGISTRY


class ScriptedModelTest(unittest.TestCase):
    def run_question(self, question, max_steps=6):
        return Agent(ScriptedModel(), max_steps=max_steps).run(question)

    def test_calculator(self):
        trace = self.run_question("帮我算一下 (12.5 + 3) * 4 等于多少？")
        self.assertEqual([step.tool for step in trace.steps], ["calculator"])
        self.assertIn("62", trace.final_answer)
        self.assertIn("(12.5+3)*4", trace.steps[0].args["expression"])

    def test_chinese_power_and_sqrt(self):
        trace = self.run_question("2 的 10 次方加上 sqrt(144) 是多少？")
        self.assertEqual(trace.steps[0].args["expression"], "(2**10)+sqrt(144)")
        self.assertIn("1036", trace.final_answer)

    def test_time_default_and_city(self):
        trace = self.run_question("现在纽约几点？")
        self.assertEqual(trace.steps[0].tool, "get_current_time")
        self.assertEqual(trace.steps[0].args["timezone"], "America/New_York")
        self.assertIn("当前时间", trace.final_answer)

        trace = self.run_question("现在几点？")
        self.assertEqual(trace.steps[0].args["timezone"], "Asia/Shanghai")

        trace = self.run_question("东京现在几点？")
        self.assertEqual(trace.steps[0].args["timezone"], "Asia/Tokyo")

    def test_unit_conversion(self):
        trace = self.run_question("30 摄氏度等于多少华氏度？")
        self.assertEqual(trace.steps[0].tool, "unit_convert")
        self.assertEqual(trace.steps[0].args["value"], 30)
        self.assertIn("86", trace.final_answer)

    def test_dependent_multi_step(self):
        trace = self.run_question("5 公里等于多少英里？再乘以 2 是多少？")
        self.assertEqual([step.tool for step in trace.steps], ["unit_convert", "calculator"])
        # 第二步必须使用第一步的真实结果，而不是重复 5*2
        self.assertIn("3.106855961*2", trace.steps[1].args["expression"])
        self.assertIn("6.213711922", trace.final_answer)

    def test_rounding(self):
        trace = self.run_question("100 除以 7，保留两位小数。")
        self.assertEqual([step.tool for step in trace.steps], ["calculator", "calculator"])
        self.assertIn("round(", trace.steps[1].args["expression"])
        self.assertIn("14.29", trace.final_answer)

    def test_rounding_after_unit(self):
        trace = self.run_question("5 公里等于多少英里？保留两位小数。")
        self.assertEqual([step.tool for step in trace.steps], ["unit_convert", "calculator"])
        self.assertIn("3.11", trace.final_answer)

    def test_percent(self):
        trace = self.run_question("100 的 20% 是多少？")
        self.assertEqual(trace.steps[0].tool, "calculator")
        self.assertIn("20", trace.final_answer)

    def test_tool_error_is_honest(self):
        trace = self.run_question("1 除以 0 等于多少？")
        self.assertEqual(len(trace.steps), 1)
        self.assertFalse(trace.steps[0].ok)
        self.assertEqual(trace.steps[0].error_type, "tool_error")
        self.assertIn("没有", trace.final_answer)
        self.assertIn("除数不能为 0", trace.final_answer)

    def test_out_of_scope_question_explains_offline_mode(self):
        trace = self.run_question("帮我写一首关于秋天的诗")
        self.assertEqual(trace.steps, [])
        self.assertIn("离线演示模式", trace.final_answer)
        self.assertIn("LLM_API_KEY", trace.final_answer)

    def test_max_steps_offline(self):
        trace = self.run_question("5 公里等于多少英里？再乘以 2 是多少？", max_steps=1)
        self.assertEqual(trace.stopped_reason, "max_steps")
        self.assertEqual(len(trace.steps), 1)
        self.assertIn("已达到最大工具调用步数", trace.final_answer)

    def test_schema_is_valid_for_openai(self):
        schema = REGISTRY.openai_schema()
        names = [item["function"]["name"] for item in schema]
        self.assertIn("calculator", names)
        for item in schema:
            self.assertIn("description", item["function"])
            self.assertEqual(item["function"]["parameters"]["type"], "object")


if __name__ == "__main__":
    unittest.main()
