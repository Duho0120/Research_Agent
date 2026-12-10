import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from research_agent.process_status import process_is_running


class ProcessStatusTest(unittest.TestCase):
    def test_invalid_pids(self):
        for pid in (None, 0, -1, True, "invalid"):
            self.assertFalse(process_is_running(pid))

    def test_probe_does_not_terminate_a_real_child(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
        try:
            self.assertTrue(process_is_running(child.pid))
            self.assertIsNone(child.poll())
            child.wait(timeout=10)
            self.assertFalse(process_is_running(child.pid))
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)

    @unittest.skipUnless(os.name == "nt", "Windows-only safety check")
    def test_windows_probe_never_uses_kill(self):
        with patch("research_agent.process_status.os.kill", side_effect=AssertionError("must not signal")):
            self.assertTrue(process_is_running(os.getpid()))
