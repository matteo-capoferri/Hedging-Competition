import subprocess
import sys
import unittest


class PchipDeliveryTests(unittest.TestCase):
    def test_pinned_runtime_in_isolation(self):
        # The workspace and delivery use two revisions of the same namespaces.
        completed = subprocess.run(
            [sys.executable, "-m", "experiments.benchmark_robustness.check_operational", "-q"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
