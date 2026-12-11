"""AIDS subgraph-counting plots in the exact style of the paper's Fig. 10 and Fig. 11.

Mirrors finchtensorbench ``stats_comparison.plot_accuracy`` / ``plot_geomean``:
tab20 colours, log2 ratio clipped to +-10 with the value printed on clipped bars and
an "x" on bars within 0.1 of zero. Reads results/subgraph_stats_aids.csv.

Run::

    python -m finchlitebench.benchmarks.plot_aids_paper
"""

from __future__ import annotations

import csv
import sys
import math

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure

from finchlitebench.benchmarks.subgraph_stats_benchmark import (
    AIDS_SHAPES,
    PLOT_MODELS,
    RESULTS_DIR,
    SAMPLE_NNZ,
    aids_queries,
)


def load():
    keep = {q for _, _, q in aids_queries()}
    with open(RESULTS_DIR / "subgraph_stats_aids.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if r["case"] in keep]
    results: dict[str, dict[str, dict[str, float]]] = {}
    for r in rows:
        shape = r["group"].split("_")[0]
        folder, q = r["case"].split("/")
        label = f"{folder}/{q.replace('uf_Q_', 'q')}"
        results.setdefault(shape, {}).setdefault(label, {})[r["model"]] = float(r["ratio"])
    return results


def label(value):
    return "inf" if math.isinf(value) else f"{value:+.1f}"


def plot_accuracy(results, n_queries, clip=10):
    shapes = [s for s in AIDS_SHAPES if s in results]
    models = list(PLOT_MODELS)
    width = 0.8 / len(models)
    fig = Figure(figsize=(18, 4 * len(shapes)), layout="constrained")
    axes = fig.subplots(len(shapes), 1)
    for ax, shape in zip(np.atleast_1d(axes), shapes, strict=True):
        queries = list(results[shape])
        x = np.arange(len(queries))
        for index, model in enumerate(models):
            with np.errstate(divide="ignore"):
                values = np.log2([results[shape][q][model] for q in queries])
            positions = x + (index - (len(models) - 1) / 2) * width
            color = colormaps["tab20"](index / 19)
            ax.bar(positions, np.clip(values, -clip, clip), width=width, color=color, label=model, zorder=3)
            for position, value in zip(positions, values, strict=True):
                if abs(value) < 0.1:
                    ax.plot(position, 0, marker="x", color=color, markersize=5)
                elif abs(value) > clip:
                    ax.text(position, np.sign(value) * clip * 0.95, label(value), ha="center", va="center",
                            fontsize=5, rotation=90)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set(title=shape, ylabel="log2(estimated / actual nnz)", ylim=(-clip, clip))
        ax.set_xticks(x, queries, rotation=20, ha="right")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
    np.atleast_1d(axes)[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle(f"Sparsity estimator accuracy — G-CARE aids ({n_queries} queries) — "
                 f"sampling budget {SAMPLE_NNZ:,} nnz")
    return fig


def plot_geomean(results, n_queries):
    models = list(PLOT_MODELS)
    q_errors = {m: [] for m in models}
    for shape in results.values():
        for ratios in shape.values():
            for m in models:
                r = ratios[m]
                q_errors[m].append(max(r, 1 / r))
    geomeans = {m: float(np.exp(np.mean(np.log(v)))) for m, v in q_errors.items()}
    finite = [v for v in geomeans.values() if math.isfinite(v)]
    top = 2.0 ** (math.ceil(math.log2(max(finite))) + 2)
    fig = Figure(figsize=(14, 6), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(models))
    heights = [min(geomeans[m], top) for m in models]
    ax.bar(x, heights, color=[colormaps["tab20"](i / 19) for i in x])
    for i, m in enumerate(models):
        if not math.isfinite(geomeans[m]):
            ax.text(i, top, "inf\n(overflow)", ha="center", va="top", fontsize=8)
    ax.axhline(1, color="black", linestyle="--", label="Perfect estimate")
    ax.set_yscale("log", base=2)
    ax.set_ylim(top=top * 1.5)
    ax.set_xticks(x, models, rotation=35, ha="right", fontsize=9)
    ax.set(ylabel="Geometric mean q-error",
           title="Estimator accuracy — G-CARE aids\n"
           + ", ".join(sorted({q.split('/')[0] for s in results.values() for q in s}))
           + f" ({n_queries} queries)")
    ax.legend()
    return fig, geomeans


def main(shapes=()):
    """Plot all shapes, or only ``shapes`` (files get a matching suffix)."""
    results = load()
    if shapes:
        results = {s: v for s, v in results.items() if s in shapes}
    suffix = "_" + "_".join(s.lower() for s in shapes) if shapes else ""
    n_queries = sum(len(s) for s in results.values())
    out = RESULTS_DIR / "aids_paper"
    out.mkdir(exist_ok=True)
    plot_accuracy(results, n_queries).savefig(out / f"accuracy{suffix}.png", dpi=100)
    plot_accuracy(results, n_queries, clip=30).savefig(out / f"accuracy_wide{suffix}.png", dpi=100)
    fig, geomeans = plot_geomean(results, n_queries)
    fig.savefig(out / f"geomean{suffix}.png", dpi=100)
    print(f"{n_queries} queries")
    for m, v in geomeans.items():
        print(f"{m:20s} {v:.6g}")
    for name in ("accuracy", "accuracy_wide", "geomean"):
        print(out / f"{name}{suffix}.png")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
