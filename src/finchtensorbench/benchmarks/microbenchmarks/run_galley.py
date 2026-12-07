import argparse
import csv
import gc
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sps

import galley_jl_python as gl
from galley_jl_python.julia import jl

from finchtensorbench.benchmarks.microbenchmarks.util import feature_matrix, isolated_runs, paper_spgemm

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
    return gl.compute(gl.lazy(a) * (gl.lazy(b) @ gl.lazy(c)))


def sddmm_inputs(k, mask, seed):
    rng = np.random.default_rng(seed + k)
    rows, cols = mask.shape
    a = rng.random((rows, k)).astype(DTYPE)
    b = rng.random((k, cols)).astype(DTYPE)
    return gl.asarray(a), gl.asarray(b), gl.asarray(mask)




######################### Chain Matmul ##########################

def matmul(a, b, c):
    return gl.compute(gl.lazy(a) @ gl.lazy(b) @ gl.lazy(c))




######################### Gustavson / Outer Product ##########################

def spgemm(a, b):
    return gl.compute(gl.lazy(a) @ gl.lazy(b))


######################### Matrix Features ##########################

@gl.compiled()
def matrix_features(a, count):
    # Row Lp norms, p = 1..count. The values are nonnegative, so no abs is needed.
    outputs = []
    for p in feature_matrix.POWERS[:count]:
        total = gl.sum(a if p == 1 else a ** p, axis=1)
        outputs.append(total if p == 1 else total ** DTYPE(1.0 / p))
    return tuple(outputs)


######################### Main ##########################

def case_specs():
    """Every case as (name, parameter), in run order. Cheap: build_case makes the inputs."""
    return ([("sddmm", density) for density in SDDMM_DENSITIES]
            + [("chain", density) for density in CHAIN_DENSITIES]
            + [("spgemm", shared) for shared in SHARED_K]
            + [(f"features_{count}", count)
               for count in range(1, len(feature_matrix.POWERS) + 1)])


def build_case(name, parameter):
    """One case's (function, inputs, reported parameter): SDDMM and the chain report
    the actual density of their sparse input, SpGEMM its shared k, the row norms the
    matrix density."""
    if name == "sddmm":
        mask = random_csr((SDDMM_ROWS, SDDMM_COLS), parameter, SEED + 2)
        b, c, mask_galley = sddmm_inputs(128, mask, SEED)
        return sddmm, (mask_galley, b, c), mask.nnz / (SDDMM_ROWS * SDDMM_COLS)
    if name == "chain":
        shape = (ROWS, COLS)
        a = gl.asarray(random_csr(shape, CHAIN_AB_DENSITY, SEED))
        b = gl.asarray(random_csr(shape, CHAIN_AB_DENSITY, SEED + 1))
        c = random_csr(shape, parameter, SEED + 2)
        return matmul, (a, b, gl.asarray(c)), c.nnz / (ROWS * COLS)
    if name == "spgemm":
        a, b = paper_spgemm.benchmark_problem(parameter)
        return spgemm, (gl.asarray(a.astype(DTYPE)), gl.asarray(b.astype(DTYPE))), parameter
    matrix = feature_matrix.make_matrix().astype(DTYPE)
    matrix.indices = matrix.indices.astype(np.intp)
    matrix.indptr = matrix.indptr.astype(np.intp)
    return matrix_features, (gl.asarray(matrix), parameter), feature_matrix.DENSITY


def cases():
    """Every case with its inputs built, as (name, function, inputs, parameter)."""
    return [(name, *build_case(name, parameter)) for name, parameter in case_specs()]


HEADER = ("benchmark", "density", "active_k", "repeat", "seconds")


def measure(name, function, inputs, parameter, writer, output):
    is_spgemm = name == "spgemm"
    density = "" if is_spgemm else parameter
    active_k = parameter if is_spgemm else ""
    label = f"active_k={active_k}" if is_spgemm else f"density={density:.6g}"
    print(f"Warming {name}: {label}", flush=True)
    # Match Finch's cache=True: compile during warmup, then reuse the plan.
    jl.Galley.set_scheduler_b(jl.Galley.galley_scheduler(cache=True))
    function(*inputs)
    samples = []
    for trial in range(5):
        gc.collect()
        start = time.perf_counter()
        result = function(*inputs)
        seconds = time.perf_counter() - start
        del result
        writer.writerow((name, density, active_k, trial, seconds))
        output.flush()
        samples.append(seconds)
    median = float(np.median(samples))
    print(f"{name}: {label}, median={median:.6g}s", flush=True)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("graph/scripts/galley_result.csv"))
    isolated_runs.add_arguments(parser)
    args = parser.parse_args(argv)
    specs = case_specs()
    if args.case is None and not args.in_process:
        isolated_runs.run_cases(Path(__file__).resolve(), HEADER, args.output, len(specs))
        print(f"Saved {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        if args.case is None:
            writer.writerow(HEADER)
        for name, parameter in (specs if args.case is None else [specs[args.case]]):
            measure(name, *build_case(name, parameter), writer, output)
    if args.case is None:
        print(f"Saved {args.output}")


if __name__ == "__main__":
    run()
