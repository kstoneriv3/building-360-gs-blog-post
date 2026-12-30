"""Run a stage and record the most memory it had on the graphics card, as the driver counts it.
Usage: python -m x5splat.gpu.watched RECORD.json MODULE ARGUMENTS..."""

import json
import os
import runpy
import shlex
import subprocess
import sys
import threading
import time

TOOL = shlex.split(os.environ.get("X5SPLAT_NVIDIA_SMI", "nvidia-smi"))


def main():
    record, module = sys.argv[1:3]
    peak, done = [0], threading.Event()

    def look():
        while not done.is_set():
            try:
                t = subprocess.run(
                    [*TOOL, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                ).stdout
                peak[0] = max(
                    [peak[0]]
                    + [
                        int(l.split(",")[1])
                        for l in t.splitlines()
                        if l.split(",")[0].strip() == str(os.getpid()) and l.split(",")[1].strip().isdigit()
                    ]
                )
            except (OSError, subprocess.SubprocessError, IndexError):
                return
            done.wait(0.5)

    thread = threading.Thread(target=look, daemon=True)
    thread.start()
    t0 = time.time()
    sys.argv = [module, *sys.argv[3:]]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        done.set()
        thread.join(5)
        with open(record, "w") as f:
            json.dump(dict(gib=round(peak[0] / 1024, 2) or None, seconds=round(time.time() - t0)), f)


main()
