import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from toolcall.llm import LLMClient, LLMError
from toolcall.agent import Agent
from toolcall.models import LLMModel


class _Handler(BaseHTTPRequestHandler):
    response_status = 200
    response_body: dict = {}
    captured: list[dict] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).captured.append({
            "path": self.path,
            "body": body,
            "auth": self.headers.get("Authorization"),
        })
        queued = type(self).response_queue
        body_data = queued.pop(0) if queued else self.response_body
        payload = json.dumps(body_data).encode("utf-8")
        self.send_response(self.response_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


class _Server:
    def __init__(self, body: dict, status: int = 200, responses: list[dict] | None = None):
        self.handler = type("Handler", (_Handler,), {
            "response_status": status,
            "response_body": body,
            "response_queue": list(responses or []),
            "captured": [],
        })
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    @property
    def captured(self):
        return self.handler.captured


TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "算数",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}]


class LLMClientTest(unittest.TestCase):
    def test_tool_call_roundtrip(self):
        body = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "我来算。",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression":"2+3"}'},
                    }],
                }
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }
        with _Server(body) as server:
            client = LLMClient(api_key="test-key", base_url=server.base_url, model="fake-model")
            data = client.chat(
                [{"role": "user", "content": "2+3"}],
                tools=TOOL_SCHEMA,
            )
            captured = server.captured[-1]

        self.assertEqual(captured["path"], "/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer test-key")
        self.assertEqual(captured["body"]["model"], "fake-model")
        self.assertEqual(captured["body"]["tools"], TOOL_SCHEMA)
        self.assertEqual(captured["body"]["tool_choice"], "auto")

        self.assertEqual(data["usage"]["total"], 16)
        self.assertEqual(data["message"]["tool_calls"][0]["function"]["name"], "calculator")

    def test_llm_model_adapter(self):
        body = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": {"expression": "1+1"}},
                    }],
                }
            }],
            "usage": {"total_tokens": 3},
        }
        with _Server(body) as server:
            model = LLMModel(LLMClient(api_key="k", base_url=server.base_url, model="m"))
            reply = model.chat([{"role": "user", "content": "1+1"}], tools=TOOL_SCHEMA)

        self.assertEqual(len(reply.tool_calls), 1)
        self.assertEqual(reply.tool_calls[0].id, "call_9")
        self.assertEqual(reply.tool_calls[0].arguments, '{"expression": "1+1"}')

    def test_full_agent_with_llm_model(self):
        first = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression":"2+3"}'},
                    }],
                }
            }],
            "usage": {"total_tokens": 10},
        }
        final = {
            "choices": [{"message": {"role": "assistant", "content": "答案是 5。"}}],
            "usage": {"total_tokens": 4},
        }
        with _Server({}, responses=[first, final]) as server:
            model = LLMModel(LLMClient(api_key="k", base_url=server.base_url, model="m"))
            trace = Agent(model, max_steps=3).run("2+3 等于多少？")

            self.assertEqual([step.tool for step in trace.steps], ["calculator"])
            self.assertIn("5", trace.final_answer)
            self.assertEqual(trace.usage["total"], 14)
            second_request = server.captured[1]["body"]["messages"]
            self.assertEqual(second_request[-1]["role"], "tool")
            self.assertIn("2+3 = 5", second_request[-1]["content"])

    def test_http_error_has_actionable_message(self):
        body = {"error": {"message": "invalid api key"}}
        with _Server(body, status=401) as server:
            client = LLMClient(api_key="bad", base_url=server.base_url)
            with self.assertRaises(LLMError) as ctx:
                client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.status, 401)
        self.assertIn("invalid api key", str(ctx.exception))
        self.assertIn("LLM_API_KEY", str(ctx.exception))

    def test_400_is_not_retried(self):
        body = {"error": {"message": "bad request"}}
        with _Server(body, status=400) as server:
            client = LLMClient(api_key="k", base_url=server.base_url, max_retries=2)
            with self.assertRaises(LLMError):
                client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(len(server.captured), 1)


if __name__ == "__main__":
    unittest.main()
