"""Run independent configurations on a single node, one process per visible GPU."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event


def sweep(data, configs, devices):
    jobs = SimpleQueue()
    for config in configs:
        jobs.put(config)
    stop = Event()

    def worker(device):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        failures = []
        while not stop.is_set():
            try:
                config = jobs.get_nowait()
            except Empty:
                break
            command = [
                sys.executable,
                "-m",
                "cs336_scaling.local.train",
                "--data",
                str(data),
                "--config",
                str(config),
            ]
            print(f"GPU {device}: {config}", flush=True)
            result = subprocess.run(command, env=env)
            if result.returncode:
                failures.append((device, config, result.returncode))
                if result.returncode < 0:
                    stop.set()
        return failures

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        try:
            return [failure for group in pool.map(worker, devices) for failure in group]
        finally:
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("configs", nargs="+", type=Path)
    args = parser.parse_args()
    devices = [
        s.strip() for s in os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    ]
    if not all(devices) or len(set(devices)) != len(devices):
        parser.error("CUDA_VISIBLE_DEVICES must contain distinct GPU IDs")
    for path in [args.data / "train.npy", args.data / "validation.npy", *args.configs]:
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    failures = sweep(args.data, args.configs, devices)
    for device, path, code in failures:
        print(f"GPU {device}: {path} exited with {code}", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
