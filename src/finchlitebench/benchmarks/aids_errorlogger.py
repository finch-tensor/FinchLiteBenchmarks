"""Fig. 12-style error-logger run on G-CARE aids, mirroring the paper repo's setup.

Same pipeline as finch-tensor/FinchLiteBenchmarks
``src/finchtensorbench/benchmarks/errorlogger_stats.py`` (Galley "bfs" factorizer,
ErrorLoggerStatsFactory over every estimator, exact counts from ExactStatsFactory),
and the same estimator set as its ``stats_comparison.py``. Instead of ``A @ A`` on a
matrix, each panel runs one G-CARE aids query. Every intermediate size the planner
asks for is logged as (exact, estimate) per estimator.

Run::

    python -m finchlitebench.benchmarks.aids_errorlogger [query ...]
"""

from __future__ import annotations

import functools
import json
import math
import os
import sys
import time

import numpy as np

from finchlitebench.benchmarks import subgraph_stats_benchmark as sb  # applies the juliapkg fix

import finch as ft  # noqa: E402
from finch.autoschedule import LogicExecutor, LogicNormalizer  # noqa: E402
from finch.autoschedule.compiler import CompilerFormLowerer, LogicCompiler  # noqa: E402
from finch.autoschedule.factorizer.galley_factorizer.galley_optimize import (  # noqa: E402
    GalleyLogicFactorizer,
)
from finch.autoschedule.formatter import GalleyFormatter  # noqa: E402
from finch.autoschedule.loop_orderer import DefaultLoopOrderer  # noqa: E402
from finch.autoschedule.tensor_stats import (  # noqa: E402
    BlockedUniformStatsFactory,
    DCStatsFactory,
    DenseStatsFactory,
    LPStatsFactory,
    UniformStatsFactory,
    VPStatsFactory,
)
from finch.autoschedule.tensor_stats.errorlogger_stats import (  # noqa: E402
    ErrorLoggerStatsFactory,
    ErrorReport,
)
from finch.autoschedule.tensor_stats.sampling_stats import SamplingStatsFactory  # noqa: E402
from finch.compile_jl.compiler import FinchJLCompiler  # noqa: E402
from finch.finch_logic import LogicSimplify  # noqa: E402
from finch.tests.stats_cases import BLOCK_COUNT, SAMPLE_NNZ, SEED  # noqa: E402

from finchlitebench.benchmarks.autoschedule.queries import gcare  # noqa: E402
from finchlitebench.benchmarks.autoschedule.queries.common import sparse_from_coords  # noqa: E402

# One query per shape: the first query of each size-6 folder.
QUERIES = ("Cycle_6/uf_Q_1_1", "Petal_6/uf_Q_2_1", "Flower_6/uf_Q_0_1", "Graph_6/uf_Q_0_1")
OUT = sb.RESULTS_DIR / "aids_errorlogger"
# Exact stats materialize planner intermediates densely, so the full 254k-vertex
# graph runs out of memory; use the first SUBSET_N vertices (set via env var).
SUBSET_N = int(os.environ.get("AIDS_SUBSET_N", "2000"))


def make_models():
    """Exactly stats_comparison.make_models() from the paper repo."""
    models = {
        "Dense": DenseStatsFactory(),
        "Uniform": UniformStatsFactory(),
        "DC": DCStatsFactory(),
        "VP": VPStatsFactory(),
        "LP": LPStatsFactory(),
        "Blocked-Uniform": BlockedUniformStatsFactory(block_count=BLOCK_COUNT),
    }
    for estimator in ("sh3", "schlosser"):
        sampling = SamplingStatsFactory(sample_nnz=SAMPLE_NNZ, estimator=estimator)
        sampling._rng = np.random.default_rng(SEED)
        models[f"Sampling_{estimator}"] = sampling
    return models


def resolve(query):
    """Accept 'Cycle_6/uf_Q_1_1' or fall back to the first file in the folder."""
    root = gcare.GCARE_DIR / "queryset" / gcare.DATASET
    if (root / f"{query}.txt").exists():
        return query
    folder = query.split("/")[0]
    return f"{folder}/{sorted((root / folder).glob('*.txt'))[0].stem}"


@functools.cache
def subset_tensors(n_keep):
    """aids restricted to vertices < n_keep. aids is ~40k small molecules with
    contiguous vertex ids (no edge spans more than 189 ids), so this keeps whole
    molecules except possibly the last one."""
    lines = (gcare.GCARE_DIR / "dataset" / gcare.DATASET / f"{gcare.DATASET}.txt").read_text().splitlines()
    v = np.array([line.split()[1:3] for line in lines if line[0] == "v"], dtype=np.int64)
    e = np.array([line.split()[1:4] for line in lines if line[0] == "e"], dtype=np.int64)
    v = v[v[:, 0] < n_keep]
    e = e[(e[:, 0] < n_keep) & (e[:, 1] < n_keep)]
    tensors = {f"V{label}": sparse_from_coords((n_keep,), v[v[:, 1] == label, 0])
               for label in np.unique(v[:, 1])}
    for label in np.unique(e[:, 2]):
        rows, cols = e[e[:, 2] == label, :2].T
        tensors[f"E{label}"] = sparse_from_coords((n_keep, n_keep), rows, cols)
    return tensors, len(e)


def subset_inputs(names, n_keep):
    """Same as gcare.query_inputs, on the subset graph."""
    tensors, _ = subset_tensors(n_keep)
    inputs = []
    for name in names:
        if name in tensors:
            inputs.append(tensors[name])
        elif name[0] == "P":
            pinned = int(name[1:])
            inputs.append(sparse_from_coords((n_keep,), [pinned] if pinned < n_keep else []))
        elif name[0] == "V":
            inputs.append(sparse_from_coords((n_keep,), []))
        else:
            inputs.append(sparse_from_coords((n_keep, n_keep), [], []))
    return tuple(inputs)


def run_query(query):
    expr, names = gcare.parse_query(gcare.GCARE_DIR / "queryset" / gcare.DATASET / f"{query}.txt")
    inputs = subset_inputs(names, SUBSET_N)
    models = make_models()
    logger = ErrorLoggerStatsFactory(*models.values())
    jl_load = GalleyLogicFactorizer(
        LogicSimplify(
            DefaultLoopOrderer(
                GalleyFormatter(CompilerFormLowerer(LogicCompiler(FinchJLCompiler())))
            )
        ),
        optimizer="bfs",
    )
    schedule = LogicNormalizer(LogicExecutor(jl_load, stats_factory=logger))
    t = time.perf_counter()
    with ft.with_default_scheduler(schedule):
        result = ft.compute(ft.einsum(expr, *(ft.defer(x) for x in inputs)))
    seconds = time.perf_counter() - t
    count = float(np.asarray(result)[()])
    names_of = {id(f): n for n, f in models.items()}
    samples = {names_of[id(f)]: s for f, s in logger.log.samples.items()}
    return logger, samples, count, seconds


def main(queries):
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for q in queries:
        q = resolve(q)
        logger, samples, count, seconds = run_query(q)
        truth = gcare.ground_truth(q)
        tag = q.replace("/", "_").lower()
        ErrorReport(logger.log).plot(str(OUT / f"errorlogger_aids_{tag}.png"))
        summary[q] = {"seconds": round(seconds, 3), "computed_count": count, "ground_truth": truth,
                      "samples": {m: [[float(e), float(x)] for e, x in s] for m, s in samples.items()}}
        n = {m: len(s) for m, s in samples.items()}
        print(f"{q:22s} {seconds:8.1f}s count={count:.0f} truth={truth} requests={n}", flush=True)
        (OUT / "aids_errorlogger.json").write_text(json.dumps(summary, indent=1))
    plot_panels(summary)


def plot_panels(summary):
    """One figure, one panel per query, in sb.plot_boxes' Fig. 12 style."""
    rows = []
    for q, d in summary.items():
        for model, pairs in d["samples"].items():
            for exact, est in pairs:
                if exact > 0 and est >= 0 and math.isfinite(est):
                    rows.append({"group": q, "model": model, "ratio": est / exact if est > 0 else math.nan})
    groups = list(summary)
    out = sb.plot_boxes(rows, groups, "Estimate / Exact Distributions (G-CARE aids, one query per shape)",
                        OUT / "aids_errorlogger_panels.png", lo=1e-3, hi=1e3)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:] or QUERIES)
