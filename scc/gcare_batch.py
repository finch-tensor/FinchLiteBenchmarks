"""Run one SGE array task's batch of G-CARE queries, each in its own time-limited process."""

import os
import subprocess
import sys
import time
from pathlib import Path

from finchlitebench.benchmarks.autoschedule.queries import gcare


BATCH_SIZE = 10  # queries per array task; 780 aids queries -> tasks 1-78
QUERY_TIMEOUT = None  # seconds before a query is stopped (None = no limit)
LOG_DIR = Path(__file__).resolve().parent / "logs"
RUNNER = "finchlitebench.benchmarks.autoschedule.initialization"


def main():
    names = sorted(spec.name for spec in gcare.SPECS)
    task = int(os.environ.get("SGE_TASK_ID", "1"))
    batch = names[(task - 1) * BATCH_SIZE : task * BATCH_SIZE]
    LOG_DIR.mkdir(exist_ok=True)
    print(f"task {task}: {len(batch)} of {len(names)} queries", flush=True)
    for name in batch:
        started = time.time()
        with open(LOG_DIR / f"{name}.log", "w") as log:
            try:
                status = subprocess.run(
                    [sys.executable, "-u", "-m", RUNNER, name],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=QUERY_TIMEOUT,
                ).returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
        print(f"{name}: {status} after {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
