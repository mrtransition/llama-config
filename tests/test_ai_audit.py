from __future__ import annotations

import contextlib
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from _fixtures import base_config, sample_hw, sample_model

from llama_config.core.ai_audit import (
    OpenAICompatAuditAdapter,
    build_audit_context,
    is_local_endpoint,
)
from llama_config.core.config import CheckItem, CheckLevel, ValidationResult
from llama_config.core.estimator import VramEstimator

VALID_CONTENT = """```json
{
  "verdict": "needs_attention",
  "summary": "上下文偏大，需确认显存余量",
  "confidence": 0.82,
  "findings": [
    {
      "severity": "warn",
      "code": "ctx_pressure",
      "message": "32K 上下文在 12GB 卡上余量偏小",
      "suggestion": "先用 16K 基准，再逐步提高",
      "evidence": "ctx_size=32768, vram_gb=12"
    }
  ]
}
```"""


@contextlib.contextmanager
def fake_ai_server(content: str, status: int = 200):
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                captured.append(json.loads(raw))
            except ValueError:
                captured.append({"raw": raw.decode("utf-8", errors="replace")})
            body = json.dumps(
                {"choices": [{"message": {"content": content}}]},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        yield endpoint, captured
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _context(model=None, config=None):
    model = model or sample_model(path="C:/secret/supersecret.gguf")
    config = config or base_config()
    hw = sample_hw()
    estimate = VramEstimator().estimate(model, config, hw)
    validation = ValidationResult(
        [CheckItem(CheckLevel.WARN, "ctx-note", "上下文需实测确认")]
    )
    return build_audit_context(
        model, hw, config, estimate, validation, objective="max_tps"
    )


class AuditContextTests(unittest.TestCase):
    def test_sensitive_fields_are_removed(self):
        model = sample_model(path="C:/secret/supersecret.gguf", name="supersecret")
        config = base_config(
            model_path="C:/secret/supersecret.gguf",
            model_name="supersecret",
            server_path="C:/tools/supersecret-server.exe",
            host="0.0.0.0",
            port=9999,
            alias="supersecret-alias",
        )
        context = _context(model, config)
        for name in ("model_path", "model_name", "server_path", "host", "port", "alias"):
            self.assertNotIn(name, context["config"])
        self.assertNotIn("path", context["model"])
        self.assertNotIn("name", context["model"])
        self.assertNotIn("supersecret", json.dumps(context, ensure_ascii=False))
        self.assertEqual(context["objective"], "max_tps")
        self.assertEqual(context["deterministic_validation"][0]["code"], "ctx-note")


class AdapterTests(unittest.TestCase):
    def test_parses_fenced_json(self):
        with fake_ai_server(VALID_CONTENT) as (endpoint, captured):
            result = OpenAICompatAuditAdapter(
                endpoint, model="test-model", timeout=5
            ).audit(_context())
        self.assertEqual(result.status, "ok", result.error)
        self.assertEqual(result.verdict, "needs_attention")
        self.assertAlmostEqual(result.confidence, 0.82)
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].severity, "warn")
        self.assertTrue(result.advisory)
        self.assertEqual(captured[0]["model"], "test-model")
        self.assertAlmostEqual(captured[0]["temperature"], 0.1)

    def test_sent_payload_is_sanitized(self):
        with fake_ai_server(VALID_CONTENT) as (endpoint, captured):
            OpenAICompatAuditAdapter(endpoint, timeout=5).audit(_context())
        raw = json.dumps(captured, ensure_ascii=False)
        self.assertNotIn("supersecret", raw)
        self.assertNotIn("C:/secret", raw)

    def test_invalid_json_returns_error(self):
        with fake_ai_server("not a json response") as (endpoint, _):
            result = OpenAICompatAuditAdapter(endpoint, timeout=5).audit(_context())
        self.assertEqual(result.status, "error")
        self.assertIn("解析失败", result.error)

    def test_remote_endpoint_blocked_by_default(self):
        adapter = OpenAICompatAuditAdapter(
            "http://example.com/v1/chat/completions"
        )
        result = adapter.audit({})
        self.assertEqual(result.status, "error")
        self.assertIn("localhost", result.error)

    def test_local_endpoint_detection(self):
        self.assertTrue(is_local_endpoint("http://127.0.0.1:8080/v1/chat/completions"))
        self.assertTrue(is_local_endpoint("http://localhost:11434/v1/chat/completions"))
        self.assertTrue(is_local_endpoint("http://[::1]:8080/v1/chat/completions"))
        self.assertFalse(is_local_endpoint("https://api.example.com/v1/chat/completions"))


if __name__ == "__main__":
    unittest.main()
