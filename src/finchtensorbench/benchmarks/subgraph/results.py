"""Helpers shared by the subgraph-matching runners, plots and comparisons."""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import socket
import statistics
from pathlib import Path

# A query finished with a correct count (or one with no ground truth to check).
DONE = ("ok", "unchecked")
STATUSES = ("ok", "unchecked", "wrong", "timeout", "oom", "error", "crash")
# What a --plan-only run can record.
PLAN_STATUSES = ("planned", "timeout", "oom", "error", "crash")

# Where and under what limits a row was measured; both runners write these.
PROVENANCE_FIELDS = (
    "host", "cpu_model", "slurm_job", "shard",
    "memory_limit_gb", "timeout_s", "first_timeout_s",
)


def parse_shard(text: str) -> tuple[int, int]:
    """``"I/N"`` -> ``(I, N)``, for shard I (0-based) of N."""
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard must be I/N, not {text!r}") from None
    if count < 1 or not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"--shard {text}: need 0 <= I < N")
    return index, count


def shard_of(items: list, shard: tuple[int, int] | None) -> list:
    """Shard I of N: every Nth item from item I. Both runners list a dataset's
    queries in the same (sorted) order, so shard I holds the same queries for
    each of them, and each shard gets a mix of the query families."""
    if shard is None:
        return list(items)
    index, count = shard
    return list(items[index::count])


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def provenance(args) -> dict:
    """The provenance columns of every row a run writes."""
    job = os.environ.get("SLURM_JOB_ID", "")
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    return {
        "host": socket.gethostname(),
        "cpu_model": cpu_model(),
        "slurm_job": job,
        "shard": f"{args.shard[0]}/{args.shard[1]}" if args.shard else "",
        "memory_limit_gb": args.memory_limit_gb,
        "timeout_s": args.timeout,
        "first_timeout_s": args.first_timeout,
    }


def read_rows(path: str | Path) -> list[dict]:
    """The rows of a results CSV, as written by either runner."""
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def geomean(values) -> float:
    """Geometric mean of the positive values (numbers or numeric strings);
    missing, empty and non-positive values are skipped."""
    xs = [float(v) for v in values if v not in (None, "") and float(v) > 0]
    return math.exp(statistics.fmean(map(math.log, xs))) if xs else float("nan")


def print_summary(rows: list[dict]) -> None:
    """Status counts and geometric-mean times of finished queries, per config."""
    planned = any(r["status"] == "planned" for r in rows)
    statuses = PLAN_STATUSES if planned else STATUSES
    finished = ("planned",) if planned else DONE
    header = "".join(f"{s:>10}" for s in statuses)
    print(f"\n{'config':38}{header}  geomean exec  geomean plan  (finished)")
    for config in dict.fromkeys(r["config"] for r in rows):
        mine = [r for r in rows if r["config"] == config]
        done = [r for r in mine if r["status"] in finished]
        counts = "".join(f"{sum(r['status'] == s for r in mine):10}" for s in statuses)
        print(
            f"{config:38}{counts}  "
            f"{geomean(r.get('exec_median_s') for r in done):11.4g}s  "
            f"{geomean(r.get('plan_total_s') for r in done):11.4g}s"
        )
