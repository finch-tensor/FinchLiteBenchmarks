import argparse
import copy
import csv
import gc
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sps

import finch as ft
from finch.autoschedule import COMPILE_JULIA_GALLEY, LogicExecutor
from finch.autoschedule.tensor_stats import DCStatsFactory, LPStatsFactory
from finch.autoschedule.tensor_stats.memo_stats import MemoStatsFactory
from finch.tensor.scalar import ConstantScalar

from finchtensorbench.benchmarks.microbenchmarks.util import feature_matrix, isolated_runs, paper_spgemm
from finchtensorbench.benchmarks.microbenchmarks.util.scheduler_trace import (
    capture_scheduler,
    configured_scheduler,
    finish_capture,
)
from finchtensorbench.benchmarks.microbenchmarks.util.search_trace import capture_search

ROWS = 5000
COLS = 5000
SDDMM_ROWS = 20000  # SDDMM uses larger matrices than chain matmul
SDDMM_COLS = 20000
SDDMM_DENSITIES = (0.001, 0.003, 0.01, 0.03, 0.1)  # >= 400K mask nonzeros, well above call overhead
CHAIN_AB_DENSITY = 0.01  # A and B in A @ B @ C
CHAIN_DENSITIES = (0.000001, 0.00001, 0.0001, 0.001, 0.01)  # C
SEED = 42

SHARED_K = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)  # SpGEMM: shared active k indices
# Every input is float32, the precision Scorch runs in (its code generator has no
# float64 sparse outputs), so all four systems compute at the same precision.
DTYPE = np.float32
# Except the row norms: in float32 the planner reformats the 1%-dense 50k x 50k input
# into a dense copy from 7 norms on (~74x slower), so they stay float64.
FEATURES_DTYPE = np.float64

# The statistics COMPILE_JULIA_GALLEY's executor plans with: LP bounds by default,
# or degree constraints, the preset's own.
STATS = {"lp": LPStatsFactory, "dc": DCStatsFactory}


def with_stats(preset, stats):
    """A copy of preset whose executor plans with the named statistics."""

    def clone(stage):
        copied = copy.copy(stage)
        if isinstance(copied, LogicExecutor):
            copied.stats_factory = MemoStatsFactory(STATS[stats]())
        for attr in ("ctx", "ctx_lower", "ctx_load"):
            child = getattr(stage, attr, None)
            if child is not None:
                setattr(copied, attr, clone(child))
        return copied

    return clone(preset)


PRESET = with_stats(COMPILE_JULIA_GALLEY, "lp")


def random_csr(shape, density, seed):
    matrix = sps.csr_array(sps.random(
        *shape, density=density, format="csr",
        random_state=np.random.default_rng(seed), data_rvs=np.ones,
    )).astype(DTYPE)
    matrix.indices = matrix.indices.astype(np.intp)
    matrix.indptr = matrix.indptr.astype(np.intp)
    return matrix


######################### SDDMM ##########################

def sddmm(a, b, c):
    return ft.compute(ft.defer(a) * (ft.defer(b) @ ft.defer(c)))

def sddmm_inputs(k: int, c_scipy: sps.csr_array, seed: int):
    rng = np.random.default_rng(seed + k)
    rows, cols = c_scipy.shape
    a = rng.random((rows, k)).astype(DTYPE)
    b = rng.random((k, cols)).astype(DTYPE)
    return (
        ft.asarray(a),
        ft.asarray(b),
        ft.asarray(c_scipy),
    )



######################### Chain Matmul ##########################

def matmul(a, b, c):
    return ft.compute(ft.defer(a) @ ft.defer(b) @ ft.defer(c))



######################### Gustavson / Outer Product ##########################

def spgemm(a, b):
    return ft.compute(ft.defer(a) @ ft.defer(b))


######################### Matrix Features ##########################

def matrix_features(a, count):
    # Row Lp norms, p = 1..count. The values are nonnegative, so no abs is needed.
    x = ft.defer(a)
    outputs = []
    for p in feature_matrix.POWERS[:count]:
        powered = x if p == 1 else x ** ConstantScalar(np.int64(p))
        total = ft.sum(powered, axis=1)
        outputs.append(total if p == 1 else total ** ConstantScalar(FEATURES_DTYPE(1.0 / p)))
    return ft.compute(tuple(outputs))


######################### Main ##########################

def warm_case(name, function, inputs, parameter, *, capture=False):
    workspaces = {"gustavson": True, "outer": False}.get(name)
    if name.startswith("features_"):
        label = f"features={inputs[1]}"
    elif workspaces is None:
        label = f"density={parameter:.6g}"
    else:
        mode = "enabled" if workspaces else "disabled"
        label = f"shared_k={parameter}, workspace insertion={mode}"
    print(f"Warming {name}: {label}", flush=True)
    if capture:
        scheduler, trace = capture_scheduler(PRESET, workspaces=workspaces)
    else:
        scheduler = configured_scheduler(PRESET, workspaces=workspaces)
        trace = None
    if capture and workspaces is not None:
        trace.events.insert(0, (
            "Paper SpGEMM dataset",
            f"Operation: A @ B; input shapes: {inputs[0].shape}, {inputs[1].shape}.\n"
            f"Original artifact: {paper_spgemm.SOURCE}\n"
            f"{paper_spgemm.ACTIVE_COLUMNS} active columns per input, "
            f"{paper_spgemm.NONZEROS_PER_COLUMN} nonzeros per active column, "
            f"{parameter} shared columns.\n"
            "The gustavson/outer names identify the workspace-on/off experiment slots; "
            "the scheduler chooses the actual loop order and storage in both.",
        ))
    with ft.with_default_scheduler(scheduler):
        if capture:
            with capture_search(trace.events):
                function(*inputs)
        else:
            function(*inputs)
    if capture:
        scheduler = finish_capture(scheduler)
    return scheduler, trace, label


def case_specs():
    """Every case as (name, parameter), in run order. Cheap: build_case makes the inputs."""
    return ([("sddmm", density) for density in SDDMM_DENSITIES]
            + [("chain", density) for density in CHAIN_DENSITIES]
            + [(name, shared) for shared in SHARED_K for name in ("gustavson", "outer")]
            + [(f"features_{count}", count)
               for count in range(1, len(feature_matrix.POWERS) + 1)])


def build_case(name, parameter):
    """One case's (function, inputs, reported parameter): SDDMM and the chain report
    the actual density of their sparse input, SpGEMM its shared k, the row norms the
    matrix density."""
    if name == "sddmm":
        mask = random_csr((SDDMM_ROWS, SDDMM_COLS), parameter, SEED + 2)
        b, c, mask_finch = sddmm_inputs(128, mask, SEED)
        return sddmm, (mask_finch, b, c), mask.nnz / (SDDMM_ROWS * SDDMM_COLS)
    if name == "chain":
        shape = (ROWS, COLS)
        a = ft.asarray(random_csr(shape, CHAIN_AB_DENSITY, SEED))
        b = ft.asarray(random_csr(shape, CHAIN_AB_DENSITY, SEED + 1))
        c = random_csr(shape, parameter, SEED + 2)
        return matmul, (a, b, ft.asarray(c)), c.nnz / (ROWS * COLS)
    if name in ("gustavson", "outer"):
        a, b = paper_spgemm.benchmark_problem(parameter)
        return spgemm, (ft.asarray(a.astype(DTYPE)), ft.asarray(b.astype(DTYPE))), parameter
    matrix = feature_matrix.make_matrix().astype(FEATURES_DTYPE)
    matrix.indices = matrix.indices.astype(np.intp)
    matrix.indptr = matrix.indptr.astype(np.intp)
    return matrix_features, (ft.asarray(matrix), parameter), feature_matrix.DENSITY


def cases():
    """Every case with its inputs built, as (name, function, inputs, parameter)."""
    return [(name, *build_case(name, parameter)) for name, parameter in case_specs()]


HEADER = ("benchmark", "density", "active_k", "repeat", "seconds", "implementation", "workspaces")


def measure(name, function, inputs, parameter, writer, output):
    is_spgemm = name in ("gustavson", "outer")
    density = "" if is_spgemm else parameter
    active_k = parameter if is_spgemm else ""
    samples = []
    scheduler, _, label = warm_case(name, function, inputs, parameter)
    workspace_mode = ("enabled" if name == "gustavson" else "disabled") if is_spgemm else ""
    implementation = f"Workspace {workspace_mode}" if is_spgemm else ""
    with ft.with_default_scheduler(scheduler):
        for trial in range(5):
            gc.collect()
            start = time.perf_counter()
            result = function(*inputs)
            seconds = time.perf_counter() - start
            del result
            writer.writerow((name, density, active_k, trial, seconds, implementation, workspace_mode))
            output.flush()
            samples.append(seconds)
    median = float(np.median(samples))
    print(f"{name}: {label}, median={median:.6g}s", flush=True)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("graph/scripts/finch_result.csv"))
    parser.add_argument("--stats", choices=sorted(STATS), default="lp",
                        help="statistics the planner estimates sizes with (default: lp)")
    isolated_runs.add_arguments(parser)
    args = parser.parse_args(argv)
    global PRESET
    PRESET = with_stats(COMPILE_JULIA_GALLEY, args.stats)
    specs = case_specs()
    if args.case is None:
        print(f"Planning with {args.stats} statistics", flush=True)
        if not args.in_process:
            isolated_runs.run_cases(Path(__file__).resolve(), HEADER, args.output,
                                    len(specs), ["--stats", args.stats])
            print(f"Saved {args.output}")
            return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if args.case is None:
            writer.writerow(HEADER)
            output.flush()
        for name, parameter in (specs if args.case is None else [specs[args.case]]):
            measure(name, *build_case(name, parameter), writer, output)
    if args.case is None:
        print(f"Saved {args.output}")


if __name__ == "__main__":
    run()
