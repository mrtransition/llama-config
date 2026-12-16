from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from _fixtures import sample_hw, write_gguf

from llama_config import cli
from llama_config.core.db import HistoryDB


class FakeDetector:
    def detect(self, selected_index: int = 0):
        return sample_hw()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for text in ("Hello", " world"):
            chunk = {"content": text}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.01)
        final = {
            "content": "",
            "stop": True,
            "timings": {"predicted_per_second": 50.0, "predicted_n": 2, "prompt_n": 3},
        }
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
        self.wfile.flush()


class CliBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_path = self.root / "test-q4_k_m.gguf"
        write_gguf(self.model_path)
        self.db_path = str(self.root / "history.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def test_benchmark_url_writes_history(self):
        out, err = io.StringIO(), io.StringIO()
        with patch("llama_config.cli.HardwareDetector", FakeDetector), patch(
            "llama_config.cli._server_flags", return_value=(None, None)
        ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([
                "benchmark", "--model", str(self.model_path),
                "--url", f"http://127.0.0.1:{self.port}",
                "--repeat", "1", "--warmup", "0", "--max-tokens", "8",
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0, err.getvalue())
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["metrics"]["error"], "")
        self.assertAlmostEqual(payload["metrics"]["tokens_per_second"], 50.0)
        self.assertGreater(len(payload["samples"]), 0)

        db = HistoryDB(self.db_path)
        records = db.list_records()
        db.close()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].status, "success")
        self.assertAlmostEqual(records[0].tokens_per_second, 50.0)


if __name__ == "__main__":
    unittest.main()
