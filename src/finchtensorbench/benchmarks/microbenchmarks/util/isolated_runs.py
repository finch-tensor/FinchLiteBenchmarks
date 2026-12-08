"""Run each microbenchmark case in a fresh Python process.

Within one process, a case's timings can depend on the cases that ran before it: the
allocator's state (glibc raises its mmap threshold after large frees, so later
allocations skip page faults), warm caches, compiled kernels. Scorch's small SpGEMMs,
for example, took 11 ms after the SDDMM cases but 24 ms in a fresh process. Running
every case in its own process makes each measurement independent of case order.

A runner lists its cases cheaply, builds only the selected case's inputs when invoked
with --case N, and writes that case's rows (no header) to --output. run_cases() is the
parent: it starts one child per case and collects their rows into the CSV.
"""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def add_arguments(parser):
    parser.add_argument(
        "--in-process", action="store_true",
        help="run every case in this one process (faster, but a case's timings can "
             "then depend on the cases before it)")
    parser.add_argument("--case", type=int, help=argparse.SUPPRESS)


def run_cases(script, header, output, count, child_args=()):
    """Run cases 0..count-1 of `script`, each as `script --case i` in a fresh process
    (inheriting this one's environment, CPU pinning and memory cap), and write the
    header and every case's rows to `output`. Exits non-zero if any case failed."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    with output.open("w", newline="", encoding="utf-8") as out, \
            tempfile.TemporaryDirectory(prefix="microbenchmark-") as folder:
        writer = csv.writer(out)
        writer.writerow(header)
        out.flush()
        for index in range(count):
            part = Path(folder) / f"case{index}.csv"
            command = [sys.executable, str(script), *child_args,
                       "--case", str(index), "--output", str(part)]
            code = subprocess.run(command).returncode
            if part.exists():
                with part.open(newline="", encoding="utf-8") as rows:
                    writer.writerows(csv.reader(rows))
                out.flush()
            if code:
                failed.append(index)
                print(f"case {index} failed (exit status {code})", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} of {count} cases failed: {failed}")
