import io
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cs336_scaling.local.sweep import sweep


class LocalSweepTest(unittest.TestCase):
    def test_workers_isolate_devices_and_report_failures(self):
        barrier = threading.Barrier(2, timeout=10)
        launched = []
        lock = threading.Lock()
        configs = [Path(f"config {i}.json") for i in range(3)]

        popen = subprocess.Popen

        def start(command, *, env, **kwargs):
            device = env["CUDA_VISIBLE_DEVICES"]
            config = Path(command[-1])
            with lock:
                launched.append((config, device))
            if config in configs[:2]:
                barrier.wait()
            child = (
                "import os, sys; device = os.environ['CUDA_VISIBLE_DEVICES']; "
                "print('metric ' + device); sys.stderr.write('XLA ' + device); "
                "sys.exit(int(sys.argv[1]))"
            )
            return popen(
                [sys.executable, "-u", "-c", child, str(int(config == configs[1]))],
                env=env,
                **kwargs,
            )

        output = io.StringIO()
        with redirect_stdout(output), patch("subprocess.Popen", side_effect=start):
            failures = sweep(Path("test data"), configs, ["1", "3"])
        lines = output.getvalue().splitlines()
        for config, device in launched:
            label = f"[GPU {device} | {config.stem}]"
            self.assertIn(f"{label} metric {device}", lines)
            self.assertIn(f"{label} XLA {device}", lines)
        self.assertCountEqual([config for config, _ in launched], configs)
        self.assertEqual({device for _, device in launched[:2]}, {"1", "3"})
        self.assertEqual(
            [(config, code) for _, config, code in failures], [(configs[1], 1)]
        )
