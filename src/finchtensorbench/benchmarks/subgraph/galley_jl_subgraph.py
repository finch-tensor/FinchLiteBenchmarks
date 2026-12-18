"""Benchmark Galley.jl (Finch.jl backend) on the subgraph-matching workloads.

Galley.jl is installed by Julia's package manager into the project in
``galley_jl/`` (pinned there to a registered release), and the worker loads the
graphs and queries as Galley.jl's experiments do.  The data, queries and true
counts are the ones :mod:`finchtensorbench.gcare` downloads for the finch
benchmark (the same files as Galley.jl's paper used).  The timing follows
:mod:`finchtensorbench.benchmarks.subgraph.subgraph_matching`, so the two CSVs line up:

* ``first``: one ``galley()`` call, compiling the query's kernels;
* ``exec``/``plan``: ``--runs`` more calls; ``exec`` is Galley.jl's execution
  time and ``plan_total`` its optimization plus execution time.  Galley.jl has
  no plan cache, so each call re-plans; its data statistics are built once at
  load and are not part of either time.

One worker at a time takes the queries in blocks of
``--max-queries-per-worker``, so no two queries are measured at once; each
worker runs one untimed query first, like the finch workers' warm-up.  A run
expects the machine to itself: on a cluster, ``run_subgraph.sh`` gives each run
an exclusive node.  ``--shard I/N`` runs every Nth query from the Ith, the same
queries as the finch benchmark's shard I/N.  As in the finch benchmark, the cold
first call may take ``--first-timeout`` seconds and the timed calls together
``--timeout`` seconds, for every query alike.  A query exceeding either, or a
worker above ``--memory-limit-gb`` of resident memory, is killed and recorded;
a fresh worker continues with the next query.  Julia is told the limit
(``--heap-size-hint``, by default 80% of it), so its garbage collector works
within it instead of letting memory grow until the worker is killed.

Julia comes from ``--julia`` (default ``$JULIA``, else ``julia`` on the PATH);
the first run installs and precompiles Galley.jl.  Run with::

    pixi run python -m finchtensorbench.benchmarks.subgraph.galley_jl_subgraph --dataset aids
"""

from __future__ import annotations

import argparse
import csv
import os
import queue
import signal
import statistics
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from finchtensorbench import gcare
from finchtensorbench.benchmarks.subgraph.results import (
    PROVENANCE_FIELDS,
    parse_shard,
    print_summary,
    provenance,
    shard_of,
)

# G-CARE datasets (directed, labelled edges) and Sun & Luo subgraph-matching
# ones (gcare.SGM_DATASETS: one vertex label, undirected unlabelled edges)
GCARE_DATASETS = ("aids", "human", "lubm80", "yago")
DATASETS = (*GCARE_DATASETS, *gcare.SGM_DATASETS)
CONFIG = "galley.jl"
FIELDS = [
    "dataset", "config", "query", "family", "status", "ground_truth", "result",
    "correct", "first_s", "plan_total_s", "opt_s", "exec_median_s", "exec_min_s",
    "exec_mean_s", "exec_samples", "error", "worker_query",
    *PROVENANCE_FIELDS,
]
WORKER = Path(__file__).with_name("galley_jl_subgraph.jl")
PROJECT = Path(__file__).with_name("galley_jl")


def julia_cmd(args):
    return [*args.julia.split(), f"--project={PROJECT}", "--startup-file=no"]


class Worker:
    """One Julia process serving queries ``first..last``."""

    def __init__(self, args, first: int, last: int):
        hint = args.heap_size_hint_gb
        if hint is None:
            hint = 0.8 * args.memory_limit_gb
        cmd = [
            *julia_cmd(args),
            *([f"--heap-size-hint={max(1, int(hint * 1024))}M"] if hint else []),
            str(WORKER), str(args.manifest), str(first), str(last), str(args.runs),
        ]
        self.log = open(args.log_dir / f"worker_{first}.log", "w")
        self.process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.log.write(line)
            self.log.flush()
            if line.startswith("@@"):
                self.lines.put(line.rstrip("\n").split("\t"))
        self.lines.put(None)

    def stop(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()
        self.log.close()


def record(args, index, status, worker_query, *, count="", first="",
           opt=(), exec_=(), error=""):
    name, family, _, expected = args.queries[index - 1]
    row = dict.fromkeys(FIELDS, "")
    row.update(dataset=args.dataset, config=CONFIG, query=name, family=family,
               status=status, ground_truth=expected, result=count, error=error,
               worker_query=worker_query, **args.provenance)
    if status == "ok":
        # Compared as float64, as the finch benchmark does (finch's counts are
        # float64; counts above 2**53 are not exact in either).
        same = expected != "" and float(count) == float(expected)
        row["correct"] = "" if expected == "" else str(same)
        if expected == "":
            row["status"] = "unchecked"
        elif not same:
            row["status"] = "wrong"
        row["first_s"] = first
        row["opt_s"] = statistics.median(opt)
        row["plan_total_s"] = statistics.median(o + e for o, e in zip(opt, exec_))
        row["exec_median_s"] = statistics.median(exec_)
        row["exec_min_s"] = min(exec_)
        row["exec_mean_s"] = statistics.mean(exec_)
        row["exec_samples"] = ";".join(f"{e:.6g}" for e in exec_)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--data-dir", type=Path, help="G-CARE data root (see gcare.data_dir)")
    parser.add_argument("--julia", default=os.environ.get("JULIA", "julia"),
                        help="Julia command, e.g. 'julia +1.11' (default: $JULIA or julia)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="seconds for a query's timed calls")
    parser.add_argument("--first-timeout", type=float,
                        help="seconds for a query's cold first call (default: --timeout)")
    parser.add_argument("--heap-size-hint-gb", type=float,
                        help="Julia --heap-size-hint (default: 80%% of --memory-limit-gb;"
                        " 0 to omit)")
    parser.add_argument("--load-timeout", type=float, default=1800.0,
                        help="seconds a worker may take to load the workload")
    parser.add_argument("--max-queries-per-worker", type=int, default=50)
    parser.add_argument("--memory-limit-gb", type=float, default=16.0)
    parser.add_argument("--queries", nargs="+",
                        help="query names, e.g. sparse_8/query_sparse_8_84 (default: all)")
    parser.add_argument("--families", nargs="+", help="e.g. dense_4 sparse_8")
    parser.add_argument("--shard", type=parse_shard, metavar="I/N",
                        help="run only shard I (0-based) of N: every Nth query from "
                        "the Ith, after --queries and --families")
    parser.add_argument("--limit", type=int, help="only the first N queries")
    parser.add_argument("--out-dir", type=Path, default=Path("graph/subgraph_matching"))
    parser.add_argument("--output", type=Path,
                        help="the CSV to write (default: <out-dir>/<dataset>_galleyjl_"
                        "<time>.csv); worker logs go in <its stem>_logs")
    args = parser.parse_args(argv)
    args.queries_wanted = args.queries
    if args.first_timeout is None:
        args.first_timeout = args.timeout

    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = args.out_dir / f"{args.dataset}_galleyjl_{stamp}.csv"
    out = args.output
    args.log_dir = out.with_name(f"{out.stem}_logs")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.provenance = provenance(args)
    # Download the dataset if needed, and list its queries as
    # (name, family, file, true count).
    if args.dataset in gcare.SGM_DATASETS:
        root = gcare.ensure_sgm_downloaded(args.dataset, args.data_dir)
        kind, graph = "sgm", root / "graph.txt"
        query_root, truth_root = root / "queries", root / "truth"
    else:
        root = gcare.ensure_downloaded(args.data_dir)
        kind, graph = "gcare", root / "dataset" / args.dataset / f"{args.dataset}.txt"
        query_root = root / "queryset" / args.dataset
        truth_root = root / "ground_truth" / args.dataset
    names = gcare.list_queries(args.dataset, args.data_dir)
    if args.queries_wanted:
        missing = set(args.queries_wanted) - set(names)
        if missing:
            parser.error(f"unknown queries: {sorted(missing)}")
        names = [name for name in names if name in set(args.queries_wanted)]
    if args.families:
        names = [name for name in names if name.split("/")[0] in args.families]
    names = shard_of(names, args.shard)
    if args.limit is not None:
        names = names[: args.limit]
    args.queries = []
    for name in names:
        truth = truth_root / f"{name}.txt"
        count = truth.read_text().split()[0] if truth.is_file() else ""
        args.queries.append((name, name.split("/")[0], query_root / f"{name}.txt", count))
    args.manifest = args.log_dir / "manifest.tsv"
    args.manifest.write_text(f"graph\t{kind}\t{graph.resolve()}\n" + "".join(
        f"query\t{path.resolve()}\n" for _, _, path, _ in args.queries))
    print(f"{args.dataset}: {len(args.queries)} queries"
          + (f" (shard {args.provenance['shard']})" if args.shard else "")
          + f", on {args.provenance['host']} ({args.provenance['cpu_model']})",
          flush=True)
    # Install and precompile the pinned Galley.jl once, before the workers
    # start, so they neither race to do it nor spend their load time on it.
    print(f"setting up Galley.jl in {PROJECT} ...", flush=True)
    subprocess.run(
        [*julia_cmd(args), "-e", "using Pkg; Pkg.instantiate(); using Galley"],
        check=True, timeout=args.load_timeout,
    )
    rows = []
    lock = threading.Lock()
    state = {"total": None, "next": 1}
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()

        def secs(row, key):
            return f"{row[key]:.4g}s" if row[key] != "" else "-"

        def emit(row):
            with lock:
                rows.append(row)
                writer.writerow(row)
                file.flush()
                print(f"  {row['status']:<9} {row['query']} exec {secs(row, 'exec_median_s')}"
                      f"  plan {secs(row, 'plan_total_s')}  first {secs(row, 'first_s')}"
                      f"  count {row['result'] or '-'} (gt {row['ground_truth'] or None})"
                      + (f"  {row['error'][:200]}" if row["error"] else ""), flush=True)

        def serve(next_q, last):
            """Serve queries next_q..last on fresh workers."""
            while next_q <= min(last, state["total"] or last):
                worker = Worker(args, next_q, last)
                deadline = time.monotonic() + args.load_timeout
                current = None  # (index, path, limit)
                served = 0
                while True:
                    try:
                        msg = worker.lines.get(timeout=0.5)
                    except queue.Empty:
                        msg = ()
                    now = time.monotonic()
                    if msg is None or (msg == () and worker.process.poll() is not None
                                       and worker.lines.empty()):
                        if current is None:
                            if next_q <= min(state["total"] or last, last):
                                worker.stop()
                                raise RuntimeError(
                                    f"worker exited before a query; see {worker.log.name}")
                            break
                        code = worker.process.wait()
                        tail = Path(worker.log.name).read_text()[-500:].replace("\n", " ")
                        status = "oom" if code == -9 or "OutOfMemory" in tail else "crash"
                        emit(record(args, current[1], status, served,
                                    error=f"exit {code}: {tail}"))
                        next_q = current[0] + 1
                        break
                    if msg and msg[0] == "@@READY":
                        with lock:
                            n = int(msg[1])
                            state["total"] = min(n, args.limit) if args.limit else n
                    elif msg and msg[0] == "@@BEGIN":
                        limit = args.first_timeout
                        current = (int(msg[1]), int(msg[1]), limit, "cold")
                        deadline = now + limit
                    elif msg and msg[0] == "@@COLD" and current is not None:
                        current = (current[0], current[1], args.timeout, "timed")
                        deadline = now + args.timeout
                    elif msg and msg[0] == "@@RESULT":
                        _, i, status, count, first, opt, exec_, err = msg
                        floats = lambda s: [float(x) for x in s.split(";") if x]
                        emit(record(args, int(i), status, served, count=count, first=float(first), opt=floats(opt),
                                    exec_=floats(exec_), error=err))
                        served += 1
                        next_q = int(i) + 1
                        current = None
                        deadline = float("inf")
                    elif msg and msg[0] == "@@DONE":
                        worker.stop()
                        next_q = max(next_q, last + 1)
                        break
                    try:  # the worker's resident memory, in GB
                        status_file = Path(f"/proc/{worker.process.pid}/status")
                        rss = next(int(line.split()[1]) / 2**20
                                   for line in status_file.read_text().splitlines()
                                   if line.startswith("VmRSS:"))
                    except (OSError, StopIteration):
                        rss = 0.0
                    if now > deadline or rss > args.memory_limit_gb:
                        over = now > deadline
                        worker.stop()
                        if current is None:
                            raise RuntimeError("worker failed to load the workload in time")
                        emit(record(args, current[1], "timeout" if over else "oom",
                                    served, error=(f"{current[3]} phase exceeded "
                                                   f"{current[2]:g}s" if over
                                                   else f"over {args.memory_limit_gb:g} GB")))
                        next_q = current[0] + 1
                        break

        def run_jobs():
            while True:
                with lock:
                    first = state["next"]
                    if state["total"] is not None and first > state["total"]:
                        return
                    state["next"] = first + args.max_queries_per_worker
                last = first + args.max_queries_per_worker - 1
                if args.limit:
                    last = min(last, args.limit)
                serve(first, last)

        run_jobs()

    print_summary(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
