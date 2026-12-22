from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from llama_config.core.config import ProcessState
from llama_config.core.process import ProcessManager


class FakePopen:
    def __init__(self, pid: int = 4242, *, wait_timeout: bool = False):
        self.pid = pid
        self.returncode = None
        self.terminated = 0
        self.killed = 0
        self.wait_timeout = wait_timeout
        self._wait_calls = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1
        if not self.wait_timeout:
            self.returncode = 0

    def wait(self, timeout=None):
        self._wait_calls += 1
        if self.wait_timeout and self._wait_calls == 1:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.killed += 1
        self.returncode = -9


class ProcessConcurrencyTests(unittest.TestCase):
    def test_start_rejects_second_run_while_starting(self):
        fake = FakePopen()
        with tempfile.TemporaryDirectory() as tmp, patch(
            "llama_config.core.process.subprocess.Popen", return_value=fake
        ):
            manager = ProcessManager(log_dir=tmp)
            try:
                self.assertTrue(manager.start(["fake"], port=65531, ready_timeout=0.2))
                self.assertFalse(manager.start(["fake"], port=65532, ready_timeout=0.2))
                self.assertEqual(manager.state, ProcessState.STARTING)
                self.assertTrue(manager.stop(timeout=1))
                self.assertEqual(manager.state, ProcessState.IDLE)
                self.assertIsNone(manager.process)
            finally:
                manager.shutdown()

    def test_concurrent_start_has_single_winner(self):
        fake = FakePopen()
        results: list[bool] = []
        with tempfile.TemporaryDirectory() as tmp, patch(
            "llama_config.core.process.subprocess.Popen", return_value=fake
        ):
            manager = ProcessManager(log_dir=tmp)
            barrier = threading.Barrier(2)

            def worker():
                barrier.wait()
                results.append(manager.start(["fake"], port=65533, ready_timeout=0.2))

            threads = [threading.Thread(target=worker), threading.Thread(target=worker)]
            try:
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=3)
                self.assertEqual(sum(results), 1)
                self.assertTrue(manager.stop(timeout=1))
            finally:
                manager.shutdown()

    def test_stop_kills_after_terminate_timeout(self):
        fake = FakePopen(wait_timeout=True)
        with tempfile.TemporaryDirectory() as tmp, patch(
            "llama_config.core.process.subprocess.Popen", return_value=fake
        ):
            manager = ProcessManager(log_dir=tmp)
            try:
                self.assertTrue(manager.start(["fake"], port=65534, ready_timeout=0.2))
                self.assertTrue(manager.stop(timeout=0.01))
                self.assertEqual(fake.terminated, 1)
                self.assertEqual(fake.killed, 1)
                self.assertEqual(manager.state, ProcessState.IDLE)
            finally:
                manager.shutdown()

    def test_stale_monitor_does_not_touch_new_generation(self):
        old_proc = FakePopen(pid=1)
        old_proc.returncode = 0
        new_proc = FakePopen(pid=2)
        with tempfile.TemporaryDirectory() as tmp:
            manager = ProcessManager(log_dir=tmp)
            manager._generation = 2
            manager.process = new_proc
            manager.state = ProcessState.STARTING
            with patch.object(manager, "_health_ok", return_value=False):
                manager._monitor_loop(1, old_proc, "127.0.0.1", 65535, 0.01)
            self.assertIs(manager.process, new_proc)
            self.assertEqual(manager.state, ProcessState.STARTING)
            manager.shutdown()

    def test_log_filename_avoids_collision(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "llama_config.core.process.subprocess.Popen", return_value=FakePopen()
        ):
            manager = ProcessManager(log_dir=tmp)
            try:
                self.assertTrue(manager.start(["fake"], port=65530, ready_timeout=0.2))
                first = manager.log_path
                self.assertTrue(manager.stop(timeout=1))
                time.sleep(0.01)
                self.assertTrue(manager.start(["fake"], port=65530, ready_timeout=0.2))
                second = manager.log_path
                self.assertNotEqual(first, second)
                self.assertTrue(manager.stop(timeout=1))
            finally:
                manager.shutdown()


if __name__ == "__main__":
    unittest.main()
