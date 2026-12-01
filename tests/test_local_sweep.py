import subprocess
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from cs336_scaling.local.sweep import sweep


class LocalSweepTest(unittest.TestCase):
    def test_workers_isolate_devices_and_report_failures(self):
        barrier = threading.Barrier(2, timeout=10)
        launched = []
        lock = threading.Lock()
        configs = [Path(f"config {i}.json") for i in range(3)]

        def run(command, env):
            device = env["CUDA_VISIBLE_DEVICES"]
            config = Path(command[-1])
            with lock:
                launched.append((config, device))
            if config in configs[:2]:
                barrier.wait()
            return subprocess.CompletedProcess(command, int(config == configs[1]))

        with patch("cs336_scaling.local.sweep.subprocess.run", side_effect=run):
            failures = sweep(Path("test data"), configs, ["1", "3"])
        self.assertCountEqual([config for config, _ in launched], configs)
        self.assertEqual({device for _, device in launched[:2]}, {"1", "3"})
        self.assertEqual(
            [(config, code) for _, config, code in failures], [(configs[1], 1)]
        )
