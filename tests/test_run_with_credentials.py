import os
import unittest
from unittest.mock import patch

from scripts import run_with_credentials


class RunWithCredentialsTest(unittest.TestCase):
    def test_loads_credentials_before_replacing_the_process(self):
        with patch.object(run_with_credentials, "apply_credentials_to_environ") as load, patch.object(
            run_with_credentials.os, "execvp", side_effect=SystemExit(0)
        ) as execute, patch.object(run_with_credentials.sys, "argv", ["runner", "python", "worker.py"]):
            with self.assertRaises(SystemExit):
                run_with_credentials.main()

        load.assert_called_once_with()
        execute.assert_called_once_with("python", ["python", "worker.py"])


if __name__ == "__main__":
    unittest.main()
