import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args, env=None, cwd=None):
    environment = os.environ.copy()
    environment["NO_COLOR"] = "1"
    for key in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        environment.pop(key, None)
    if env:
        environment.update(env)
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=cwd or ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


class CliTest(unittest.TestCase):
    def test_single_question_offline(self):
        result = run_cli("(1+2)*3 等于多少？", "--offline", "--no-color")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("calculator", result.stdout)
        self.assertIn("9", result.stdout)
        self.assertIn("离线演示", result.stdout)

    def test_json_output_is_machine_readable(self):
        result = run_cli("(1+2)*3 等于多少？", "--offline", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["backend"], "offline")
        self.assertEqual(payload["steps"][0]["tool"], "calculator")
        self.assertIn("9", payload["final_answer"])

    def test_save_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "trace.json"
            result = run_cli("2+2 等于多少？", "--offline", "--save", str(target))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(target.exists())
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["question"], "2+2 等于多少？")

    def test_demo_json_is_one_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "demo.json"
            result = run_cli("--demo", "--offline", "--json", "--save", str(target))
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(len(payload["questions"]), 7)
            self.assertTrue(target.exists())

    def test_list_tools(self):
        result = run_cli("--list-tools")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("calculator", result.stdout)
        self.assertIn("get_current_time", result.stdout)
        self.assertIn("unit_convert", result.stdout)
        self.assertIn('"type": "function"', result.stdout)

    def test_missing_key_falls_back_to_offline(self):
        result = run_cli("2+2 等于多少？")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("自动切换到离线演示模式", result.stderr)
        self.assertIn("4", result.stdout)

    def test_no_arguments_prints_usage(self):
        result = run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--demo", result.stdout)


if __name__ == "__main__":
    unittest.main()
