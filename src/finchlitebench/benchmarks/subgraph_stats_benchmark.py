"""Estimator accuracy for subgraph counting, in the style of the kernel figure (Fig. 9).

Part "patterns": edge-anchored 4-cycle and 4-clique (plus the triangle kernel for
reference) on the same datasets, models and sampling budget as
``finch/tests/stats_cases.py``. Each output is an n x n matrix masked by A[i,j];
the metric is estimated nnz / true nnz.

Part "aids": G-CARE queries on the aids graph. G-CARE's ground truth is the
homomorphism count, which equals the nnz of the full (unaggregated) join of 0/1
inputs, so the metric is again estimated nnz / true nnz.

Run::

    python -m finchlitebench.benchmarks.subgraph_stats_benchmark [patterns|aids|plot]

Results are appended to results/subgraph_stats_<part>.csv one row at a time.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import scipy.sparse as sps


def _ignore_stale_finch_juliapkg():
    """Skip site-packages/finch/juliapkg.json (old finch-tensor pins Finch.jl 1.4.0,
    which conflicts with finch-tensor-lite's 2.2.0). Affects this process only."""
    import juliapkg.deps as deps

    for name in ("deps_files", "editable_deps_files"):
        orig = getattr(deps, name)

        def filtered(orig=orig):
            return [f for f in orig() if "site-packages" not in f.lower().replace("\\", "/").split("/finch/")[0] + "/finch/"
                    or not f.lower().replace("\\", "/").endswith("site-packages/finch/juliapkg.json")]

        setattr(deps, name, filtered)


_ignore_stale_finch_juliapkg()

import finch as ft  # noqa: E402
from finch.algebra import ffuncs
from finch.autoschedule.tensor_stats.sampling_stats import SamplingStatsFactory
from finch.finch_logic import Field
from finch.autoschedule.tensor_stats import VPStatsFactory
from finch.tests.stats_cases import DATASETS, SAMPLE_NNZ, make_models


def vp_models():
    """VP is in the paper's figures but not in stats_cases.make_models()."""
    return {"VP": VPStatsFactory()}

from finchlitebench.benchmarks.autoschedule.queries import gcare

RESULTS_DIR = Path(__file__).parent / "results"
PATTERNS = ("Triangle Counting", "4-Cycle", "4-Clique")
# G-CARE shapes with cycles; acyclic shapes are left out.
AIDS_SHAPES = ("Cycle", "Petal", "Flower", "Graph")
AIDS_PER_FOLDER = 5
AIDS_MAX_SIZE = 6  # size 9+: sampling sketches stall (one Flower_9 query ran >2 h)
# Same estimators, order and colours as the paper's Fig. 9/11.
PLOT_MODELS = ("Dense", "Uniform", "DC", "VP", "LP", "Blocked-Uniform", "Sampling_sh3", "Sampling_schlosser")
COLORS = {
    "Dense": "#1f77b4",
    "Uniform": "#aec7e8",
    "DC": "#ff7f0e",
    "VP": "#ffbb78",
    "LP": "#2ca02c",
    "Blocked-Uniform": "#98df8a",
    "Sampling_sh3": "#d62728",
    "Sampling_schlosser": "#ff9896",
}
CLIP = 10.0  # log2 ratio clip, matching the kernel figure's y range
# Fig. 11 geomean uses real matrices only.
REAL_DATASETS = ("ct20stif", "roadNet-PA", "soc-sign-epinions")

i, j, k, ell = (Field(name) for name in "ijkl")


# ---------------------------------------------------------------- estimation


def estimate_all(build, fresh_models):
    """{model: estimate} for a stats expression built by ``build(factory, stats)``.

    ``stats(tensor_key, fields)`` is cached per factory. Sampling variants share
    one sketch and only swap the estimator, as in test_accuracy.py.
    """
    out = {}
    sampling_result = None
    for model, factory in fresh_models().items():
        t = time.perf_counter()
        try:
            if isinstance(factory, SamplingStatsFactory):
                if sampling_result is None:
                    sampling_result = build(factory)
                stats = factory.copy(sampling_result)
                stats.estimator = factory.estimator
            else:
                stats = build(factory)
            out[model] = (float(stats.estimate_non_fill_values()), time.perf_counter() - t, "")
        except Exception as e:  # noqa: BLE001 - record and keep going
            out[model] = (math.nan, time.perf_counter() - t, f"{type(e).__name__}: {e}"[:200])
    return out


def pattern_builder(pattern, tensor):
    def build(factory):
        @cache
        def A(*fields):
            return factory(tensor, fields)

        mul, add = ffuncs.mul, ffuncs.add
        match pattern:
            case "Triangle Counting":
                ik_kj = factory.aggregate(add, 0.0, (k,), factory.mapjoin(mul, A(i, k), A(k, j)))
                return factory.mapjoin(mul, ik_kj, A(i, j))
            case "4-Cycle":
                # C[i,j] = A[i,j] * sum_{k,l} A[j,k] A[k,l] A[l,i], as a chain of SpGEMMs.
                jl = factory.aggregate(add, 0.0, (k,), factory.mapjoin(mul, A(j, k), A(k, ell)))
                ji = factory.aggregate(add, 0.0, (ell,), factory.mapjoin(mul, jl, A(ell, i)))
                return factory.mapjoin(mul, ji, A(i, j))
            case "4-Clique":
                # C[i,j] = A[i,j] * sum_{k,l} A[i,k] A[j,k] A[i,l] A[j,l] A[k,l]
                join = factory.mapjoin(
                    mul, A(i, j), A(i, k), A(j, k), A(i, ell), A(j, ell), A(k, ell)
                )
                return factory.aggregate(add, 0.0, (k, ell), join)
        raise ValueError(pattern)

    return build


# -------------------------------------------------------------- ground truth


def true_nnz(pattern, a, batch_rows=128):
    """Exact nnz of the edge-anchored pattern output, by boolean sparse products."""
    p = sps.csr_array(a, dtype=bool)
    pt = sps.csr_array(p.T)
    total = 0
    if pattern == "Triangle Counting":
        for s in range(0, p.shape[0], batch_rows):
            rows = p[s : s + batch_rows]
            total += int((rows @ p).multiply(rows).count_nonzero())
        return total
    if pattern == "4-Cycle":
        # C[i,j] != 0  <=>  A[i,j] and (A^3)[j,i]; iterate over j.
        for s in range(0, p.shape[0], batch_rows):
            rows = p[s : s + batch_rows]
            total += int(((rows @ p) @ p).multiply(pt[s : s + batch_rows]).count_nonzero())
        return total
    if pattern == "4-Clique":
        # Edge (i,j) counts iff the common out-neighbours K = N(i) & N(j) contain
        # an edge (k,l) (k == l allowed when A[k,k]). Identical K rows are cached.
        seen: dict[bytes, bool] = {}
        coo = sps.coo_array(p)
        ei, ej = coo.row, coo.col
        for s in range(0, len(ei), 4096):
            m = sps.csr_array(p[ei[s : s + 4096]].multiply(p[ej[s : s + 4096]]), dtype=bool)
            keys = [m.indices[m.indptr[r] : m.indptr[r + 1]].tobytes() for r in range(m.shape[0])]
            todo = [r for r, key in enumerate(keys) if key not in seen]
            if todo:
                sub = m[todo]
                hits = (sub @ p).multiply(sub).sum(axis=1)
                for r, h in zip(todo, hits, strict=True):
                    seen[keys[r]] = bool(h)
            total += sum(seen[key] for key in keys)
        return total
    raise ValueError(pattern)


# --------------------------------------------------------------------- runs

def repo_models():
    """The paper repo's model set (finchtensorbench stats_comparison.make_models)."""
    from finchlitebench.benchmarks.aids_errorlogger import make_models as repo

    return repo()


MODELS = repo_models  # swapped to vp_models by the "vp" command
SUFFIX = ""
FIELDS = ["part", "group", "case", "model", "estimate", "actual", "ratio", "seconds", "error"]


def writer(part, resume=False):
    """CSV writer; with resume, append and return the cases already written."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"subgraph_stats_{part}{SUFFIX}.csv"
    done = set()
    if resume and path.exists():
        with open(path) as fh:
            done = {r["case"] for r in csv.DictReader(fh)}
    f = path.open("a" if done else "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if not done:
        w.writeheader()
    return f, w, path, done


def emit(w, f, part, group, case, actual, estimates):
    for model, (est, sec, err) in estimates.items():
        ratio = max(est, 1) / max(actual, 1) if not math.isnan(est) else math.nan
        w.writerow(dict(part=part, group=group, case=case, model=model, estimate=est,
                        actual=actual, ratio=ratio, seconds=f"{sec:.3f}", error=err))
    f.flush()


def run_patterns(datasets=None):
    f, w, path, _ = writer("patterns")
    for name, make in DATASETS.items():
        if datasets and name not in datasets:
            continue
        a = sps.csr_array(make())
        tensor = ft.asarray(a)
        for pattern in PATTERNS:
            t = time.perf_counter()
            actual = true_nnz(pattern, a)
            t_true = time.perf_counter() - t
            estimates = estimate_all(pattern_builder(pattern, tensor), MODELS)
            emit(w, f, "patterns", pattern, name, actual, estimates)
            t_est = sum(sec for _, sec, _ in estimates.values())
            print(f"{name:18s} {pattern:18s} true={actual:<12d} truth {t_true:7.1f}s  est {t_est:7.1f}s", flush=True)
    f.close()
    return path


def aids_queries():
    root = gcare.GCARE_DIR / "queryset" / gcare.DATASET
    for folder in sorted(root.iterdir()):
        shape, size = folder.name.split("_")
        if shape not in AIDS_SHAPES or int(size) > AIDS_MAX_SIZE:
            continue
        # G-CARE folders hold many vertex-renumbered copies of the same query; keep
        # the first file of each (vertex labels, edge labels, true count) signature.
        seen = set()
        for q in sorted(folder.glob("*.txt")):
            name = f"{folder.name}/{q.stem}"
            lines = [line.split() for line in q.read_text().splitlines()[1:] if line]
            sig = (tuple(sorted(tuple(p[2:4]) for p in lines if p[0] == "v")),
                   tuple(sorted(p[3] for p in lines if p[0] == "e")),
                   gcare.ground_truth(name))
            if sig in seen:
                continue
            seen.add(sig)
            yield shape, int(size), name
            if len(seen) == AIDS_PER_FOLDER:
                break


def aids_builder(query):
    expr, names = gcare.parse_query(gcare.GCARE_DIR / "queryset" / gcare.DATASET / f"{query}.txt")
    index_terms = expr.split("->")[0].split(",")
    tensors = gcare.query_inputs(names, None)
    fields = {c: Field(c) for c in set("".join(index_terms))}

    def build(factory):
        stats = [factory(t, tuple(fields[c] for c in idx)) for t, idx in zip(tensors, index_terms, strict=True)]
        return factory.mapjoin(ffuncs.mul, *stats)

    return build


def run_aids(limit=None):
    f, w, path, done = writer("aids", resume=True)
    for n, (shape, size, query) in enumerate(aids_queries()):
        if limit is not None and n >= limit:
            break
        if query in done:
            continue
        actual = gcare.ground_truth(query)
        estimates = estimate_all(aids_builder(query), MODELS)
        emit(w, f, "aids", f"{shape}_{size}", query, actual, estimates)
        t_est = sum(sec for _, sec, _ in estimates.values())
        bad = [m for m, (e, _, _) in estimates.items() if math.isnan(e)]
        print(f"{query:24s} true={actual:<14d} est {t_est:7.1f}s {'errors: ' + ','.join(bad) if bad else ''}", flush=True)
    f.close()
    return path


# --------------------------------------------------------------------- plots


def load(part):
    """Rows from subgraph_stats_<part>.csv plus the separate VP pass, if present."""
    rows = []
    for suffix in ("", "_vp"):
        path = RESULTS_DIR / f"subgraph_stats_{part}{suffix}.csv"
        if path.exists():
            with open(path) as fh:
                rows += list(csv.DictReader(fh))
    for r in rows:
        r["ratio"] = float(r["ratio"])
    return rows


def geomean(xs):
    xs = [x for x in xs if x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else math.nan


def models_in(rows):
    return [m for m in PLOT_MODELS if any(r["model"] == m for r in rows)]


def plot_bars(rows, groups, cases_of, title, out, xlabel_rot=30):
    """Fig. 9 style: one panel per group, grouped bars of log2(est/true) per case."""
    import matplotlib.pyplot as plt

    models = models_in(rows)
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 2.9 * len(groups)), squeeze=False)
    width = 0.8 / len(models)
    for ax, group in zip(axes[:, 0], groups, strict=True):
        cases = cases_of(group)
        for m_idx, model in enumerate(models):
            vals = []
            for case in cases:
                g = geomean([r["ratio"] for r in rows
                             if r["group"] == group and r["case"] == case and r["model"] == model])
                vals.append(np.clip(math.log2(g), -CLIP, CLIP) if g == g else np.nan)
            x = np.arange(len(cases)) + (m_idx - (len(models) - 1) / 2) * width
            ax.bar(x, vals, width, color=COLORS[model], label=model)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_ylim(-CLIP - 0.5, CLIP + 0.5)
        ax.set_xticks(np.arange(len(cases)))
        ax.set_xticklabels(cases, rotation=xlabel_rot, ha="right", fontsize=8)
        ax.set_title(group, fontsize=10)
        ax.set_ylabel("log2(estimate / exact)", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_geomean(rows, title, out):
    """Fig. 11 style: geometric-mean q-error per estimator, log2 axis, q = max(r, 1/r)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator

    models = models_in(rows)
    q = [geomean([max(r["ratio"], 1 / r["ratio"]) for r in rows if r["model"] == m and r["ratio"] > 0])
         for m in models]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(models, q, color=[COLORS[m] for m in models])
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(LogLocator(base=2, numticks=20))
    top = max(v for v in q if v == v)
    ax.set_ylim(2 ** -0.6, 2 ** (math.log2(top) + 0.6))
    ax.axhline(1, color="black", ls="--", label="Perfect estimate")
    ax.legend(loc="upper right")
    ax.set_ylabel("Geometric mean q-error")
    ax.set_title(title, fontsize=12)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_boxes(rows, groups, title, out, lo=0.1, hi=10.0):
    """Fig. 12 style: per panel, horizontal box of estimate/exact for each estimator."""
    import matplotlib.pyplot as plt

    models = models_in(rows)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 0.55 * len(models) + 1.6),
                             squeeze=False, sharey=True)
    for ax, group in zip(axes[0], groups, strict=True):
        for y, model in enumerate(models):
            vals = np.array([r["ratio"] for r in rows if r["group"] == group and r["model"] == model])
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if not len(vals):
                continue
            med = float(np.median(vals))
            color = "#a6c8e4" if med < 1 else "#fdd0a2"
            edge = "#1f77b4" if med < 1 else "#e6550d"
            ax.boxplot(np.clip(vals, lo, hi), positions=[y], vert=False, widths=0.6, patch_artist=True,
                       showfliers=False, boxprops=dict(facecolor=color, edgecolor=edge),
                       medianprops=dict(color=edge), whiskerprops=dict(color=edge), capprops=dict(color=edge))
            if vals.max() > hi:
                ax.annotate(f"{vals.max():.4g}x", (hi, y), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7, color="#e6550d", annotation_clip=False)
            if vals.min() < lo:
                ax.annotate(f"{vals.min():.3g}x", (lo, y + 0.38), xytext=(2, 0), textcoords="offset points",
                            va="center", ha="left", fontsize=7, color="#1f77b4")
        ax.axvline(1, color="black", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        if (lo, hi) == (0.1, 10.0):
            ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
        ax.grid(axis="x", which="both", alpha=0.3)
        ax.set_title(group, fontsize=10)
    n = {m: sum(1 for r in rows if r["group"] == groups[0] and r["model"] == m) for m in models}
    axes[0, 0].set_yticks(range(len(models)), [f"{m} (n={n[m]})" for m in models], fontsize=8)
    axes[0, 0].set_ylabel("Estimator\n(n = number of queries)", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.supxlabel("Estimate / exact (log scale; 1 = exact)   Blue < 1: underestimation; orange > 1: overestimation",
                  fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_all():
    outs = []
    rows = load("patterns")
    if rows:
        cases = list(dict.fromkeys(r["case"] for r in rows))
        groups = [g for g in PATTERNS if any(r["group"] == g for r in rows)]
        outs.append(plot_bars(rows, groups, lambda g: cases,
                              f"Sparsity estimator accuracy - subgraph patterns - sampling budget {SAMPLE_NNZ:,} nnz",
                              RESULTS_DIR / "subgraph_stats_patterns.png"))
        real = [r for r in rows if r["case"] in REAL_DATASETS]
        if real:
            names = ", ".join(d for d in REAL_DATASETS if any(r["case"] == d for r in real))
            outs.append(plot_geomean(real, f"Estimator accuracy - real matrices only\n{names} ({len(groups)} patterns each)",
                                     RESULTS_DIR / "subgraph_stats_patterns_geomean.png"))
        outs.append(plot_boxes(rows, groups, "Estimate / Exact distributions across datasets (subgraph patterns)",
                               RESULTS_DIR / "subgraph_stats_patterns_boxes.png"))
    # Only the first AIDS_PER_FOLDER queries per folder, even if more were run.
    keep = {q for _, _, q in aids_queries()}
    rows = [r for r in load("aids") if r["case"] in keep]
    if rows:
        for r in rows:
            shape, _ = r["group"].split("_")
            folder, q = r["case"].split("/")
            r["case"], r["group"] = f"{folder}/{q.replace('uf_Q_', 'q')}", shape
        shapes = [s for s in AIDS_SHAPES if any(r["group"] == s for r in rows)]
        outs.append(plot_bars(rows, shapes,
                              lambda s: list(dict.fromkeys(r["case"] for r in rows if r["group"] == s)),
                              f"Cardinality estimator accuracy - G-CARE aids - sampling budget {SAMPLE_NNZ:,} nnz",
                              RESULTS_DIR / "subgraph_stats_aids.png", xlabel_rot=60))
        n_q = len({r["case"] for r in rows})
        outs.append(plot_geomean(rows, f"Estimator accuracy - G-CARE aids\n{n_q} queries ({', '.join(shapes)})",
                                 RESULTS_DIR / "subgraph_stats_aids_geomean.png"))
        outs.append(plot_boxes(rows, shapes, "Estimate / Exact distributions per query shape (G-CARE aids)",
                               RESULTS_DIR / "subgraph_stats_aids_boxes.png", lo=1e-6, hi=1e6))
    for o in outs:
        print(o)
    return outs


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    arg = sys.argv[2:] or None
    if part == "vp":
        # VP only, written to *_vp.csv and merged at plot time.
        MODELS, SUFFIX = vp_models, "_vp"
        run_patterns()
        run_aids()
    if part in ("patterns", "all"):
        run_patterns(arg)
    if part in ("aids", "all"):
        run_aids(int(arg[0]) if arg else None)
    plot_all()
