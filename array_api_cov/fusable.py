#!/usr/bin/env python3
"""Array API functions that finch and scorch can fuse, listed by hand.

    envs/finch/bin/python fusable.py
    envs/finch/bin/python fusable.py --latex     # each library's names, as LaTeX
    envs/finch/bin/python fusable.py --api-version 2025.12

The lists below cover the spec's functions that return arrays (in Array API
2024.12, which pass_rate.py tests, 165, of which linalg.matmul,
matrix_transpose, tensordot and vecdot repeat top-level ones; 2025.12 adds
isin), read off each library's source. This prints them by spec category, after
checking that they cover the spec.

finch   fusable: the function has a lazy implementation, which builds a program
        for finch's scheduler (finch.interface.lazy), the eager function hands
        deferred inputs to it, and the program uses no masks: pattern tensors
        or boolean selectors that it contracts with to move, select or scan
        data (reshape, roll, take, sort, cumulative_sum, ...). finch-tensor
        fdfa8281.
scorch  fusable: @scorch.compile fuses it, which takes a matmul and a chain of
        +, * (with arguments of the function), relu, sigmoid and tanh after
        it (scorch/trace.py). Of the spec's functions, scorch implements only
        matmul; the rest are torch's, through scorch's module __getattr__.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FINCH = {
    "creation": "empty empty_like full full_like meshgrid ones ones_like zeros zeros_like",
    "data_type": "astype",
    "elementwise": "abs acos acosh add asin asinh atan atan2 atanh bitwise_and "
                   "bitwise_invert bitwise_left_shift bitwise_or bitwise_right_shift "
                   "bitwise_xor ceil clip conj copysign cos cosh divide equal exp expm1 "
                   "floor floor_divide greater greater_equal hypot imag isfinite isinf "
                   "isnan less less_equal log log10 log1p log2 logaddexp logical_and "
                   "logical_not logical_or logical_xor maximum minimum multiply negative "
                   "nextafter not_equal positive pow real reciprocal remainder round sign "
                   "signbit sin sinh sqrt square subtract tan tanh trunc",
    "linalg": "linalg.cross linalg.matmul linalg.matrix_norm linalg.matrix_transpose "
              "linalg.outer linalg.tensordot linalg.vecdot linalg.vector_norm",
    "linear_algebra": "matmul matrix_transpose tensordot vecdot",
    "manipulation": "broadcast_arrays broadcast_to expand_dims moveaxis permute_dims squeeze",
    "searching": "argmax argmin count_nonzero where",
    "statistical": "max mean min prod std sum var",
    "utility": "all any",
}
FINCH_CAVEATS = {
    "linalg.matrix_norm": "lazy for ord fro, ±1, ±inf (not 2, -2, nuc); eager calls use SciPy",
    "linalg.cross": "contracts with the constant ±1 Levi-Civita tensor; eager calls use NumPy",
}
FINCH_NOT = {
    # Masks (pattern tensors in finch.tensor.patterns, or selectors built in lazy.py).
    "eye": "is a pattern tensor (EyeTensor)",
    "tril triu": "triangle masks",
    "reshape": "reshape mask (ReshapeMaskTensor)",
    "flip": "reverse mask",
    "roll": "roll mask",
    "repeat": "repeat mask",
    "concat stack tile": "an eye mask per input (stack and tile through concat)",
    "take unstack": "one-hot take mask (unstack through take)",
    "take_along_axis": "index-equality mask",
    "searchsorted": "eye and one-hot masks",
    "argsort sort": "odd-even merge sort network masks",
    "cumulative_prod cumulative_sum": "pair-sum, pair-carry and parity masks (a scan)",
    "diff": "eye difference matrices",
    # No program.
    "asarray": "converts concrete data; builds no program",
    "arange linspace": "computed by NumPy, deferred as constants",
    "from_dlpack isin nonzero unique_all unique_counts unique_inverse unique_values":
        "not implemented",
    "fft.fft fft.fftfreq fft.fftn fft.fftshift fft.hfft fft.ifft fft.ifftn "
    "fft.ifftshift fft.ihfft fft.irfft fft.irfftn fft.rfft fft.rfftfreq fft.rfftn":
        "eager only (SciPy)",
    "linalg.cholesky linalg.det linalg.eigh linalg.eigvalsh linalg.inv "
    "linalg.matrix_power linalg.matrix_rank linalg.pinv linalg.qr linalg.slogdet "
    "linalg.solve linalg.svd linalg.svdvals": "eager only (NumPy, SciPy)",
    "linalg.diagonal linalg.trace": "compute their input, then NumPy's diagonal",
}

SCORCH = {"linear_algebra": "matmul", "elementwise": "add multiply tanh"}
SCORCH_CAVEATS = {
    "matmul": "the only one through the autoscheduler (einsum's Scheduler.auto_schedule), "
              "for 2-D x 2-D without a prebuilt kernel; 2-D x 1-D (spmv) and the "
              "prebuilt kernels have fixed schedules",
    "add": "as + after a matmul, in @scorch.compile",
    "multiply": "as * after a matmul, in @scorch.compile",
    "tanh": "after a matmul, in @scorch.compile",
}


def spec(version):
    """{function: category} for the spec's functions that return arrays."""
    import inspect

    os.environ.setdefault("ARRAY_API_TESTS_MODULE", "numpy")
    os.environ["ARRAY_API_TESTS_VERSION"] = version
    sys.path.insert(0, str(ROOT / "array-api-tests"))
    from array_api_tests import stubs

    def returns_array(f):  # ~array is the stubs' TypeVar
        return "~array" in str(inspect.signature(f).return_annotation)

    funcs = {f.__name__: c for c, fs in stubs.category_to_funcs.items()
             for f in fs if returns_array(f)}
    funcs.update({f"{e}.{f.__name__}": e for e, fs in stubs.extension_to_funcs.items()
                  for f in fs if returns_array(f)})
    return funcs


def names(listing):
    return {name: category for category, names in listing.items() for name in names.split()}


def latex(listing):
    """The listing's names as one paragraph of LaTeX."""
    return ", ".join(r"\texttt{%s}" % name.replace("_", r"\_") for name in sorted(names(listing)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latex", action="store_true", help="print each library's names as LaTeX")
    p.add_argument("--api-version", default="2024.12", help="(default: %(default)s)")
    args = p.parse_args()

    functions = spec(args.api_version)
    finch, scorch = names(FINCH), names(SCORCH)
    finch_not = {name for names in FINCH_NOT for name in names.split()}
    for listing in (finch, scorch):
        for name, category in listing.items():
            assert functions.get(name) == category, (name, category)
    # FINCH_NOT may name functions of other versions of the spec.
    assert not finch.keys() & finch_not and functions.keys() <= finch.keys() | finch_not, \
        sorted(functions.keys() - finch.keys() - finch_not)

    if args.latex:
        for name, listing in (("finch", FINCH), ("scorch", SCORCH)):
            print(f"% {name}: {len(names(listing))} of {len(functions)} fusable "
                  f"(Array API {args.api_version})\n{latex(listing)}\n")
        return
    print(f"Array API {args.api_version} functions returning arrays\n")
    print(f"{'category':16} {'finch':>6} {'scorch':>6} {'spec':>5}")
    total = Counter(functions.values())
    finch_n, scorch_n = Counter(finch.values()), Counter(scorch.values())
    for category, n in total.most_common():
        print(f"{category:16} {finch_n[category]:6} {scorch_n[category]:6} {n:5}")
    n = len(functions)
    print(f"{'total':16} {len(finch):6} {len(scorch):6} {n:5}")
    print(f"{'':16} {100 * len(finch) / n:5.0f}% {100 * len(scorch) / n:5.0f}%")
    for name, caveats in (("finch", FINCH_CAVEATS), ("scorch", SCORCH_CAVEATS)):
        print(f"\n{name}:")
        for function, caveat in caveats.items():
            print(f"  {function}: {caveat}")
    print("\nfinch, not fusable:")
    for names_, reason in FINCH_NOT.items():
        if in_spec := [name for name in names_.split() if name in functions]:
            print(f"  {reason}: {' '.join(in_spec)}")


if __name__ == "__main__":
    main()
