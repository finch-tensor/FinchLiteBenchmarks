"""G-CARE subgraph-matching queries on the real aids graph, one spec per query file."""

import functools
from pathlib import Path

import numpy as np

import finch as fl

from finchlitebench.benchmarks.autoschedule.queries.common import sparse_from_coords
from finchlitebench.benchmarks.autoschedule.spec import BenchmarkCase, make_spec


# G-CARE layout: dataset/<name>/<name>.txt, queryset/<name>/<Shape_k>/<query>.txt.
GCARE_DIR = Path(__file__).resolve().parents[5] / "data" / "gcare"
DATASET = "aids"
# Query files to benchmark, relative to queryset/<dataset>, e.g. "Petal_6/uf_Q_2_1".
# Empty means all of them (780 for aids).
QUERIES = ()


@functools.cache
def graph_tensors(dataset):
    """Size and sparse tensors of a G-CARE graph: V{label} vectors, E{label} matrices."""
    lines = (GCARE_DIR / "dataset" / dataset / f"{dataset}.txt").read_text().splitlines()
    v = np.array([line.split()[1:3] for line in lines if line[0] == "v"], dtype=np.int64)
    e = np.array([line.split()[1:4] for line in lines if line[0] == "e"], dtype=np.int64)
    n = int(v[:, 0].max()) + 1
    tensors = {
        f"V{label}": sparse_from_coords((n,), v[v[:, 1] == label, 0])
        for label in np.unique(v[:, 1])
    }
    for label in np.unique(e[:, 2]):
        rows, cols = e[e[:, 2] == label, :2].T
        tensors[f"E{label}"] = sparse_from_coords((n, n), rows, cols)
    return n, tensors


def parse_query(path):
    """Einsum string and operand names for a G-CARE query file."""
    terms = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields[0] == "v":
            vertex, label, pinned = chr(97 + int(fields[1])), fields[2], fields[3]
            if label != "-1":
                terms.append((vertex, f"V{label}"))
            if pinned != "-1":
                terms.append((vertex, f"P{pinned}"))
        elif fields[0] == "e":
            edge = chr(97 + int(fields[1])) + chr(97 + int(fields[2]))
            terms.append((edge, f"E{fields[3]}"))
    return ",".join(index for index, _ in terms) + "->", [name for _, name in terms]


def query_inputs(names, case):
    """The named graph tensors; unknown labels are empty and P{id} is one-hot."""
    n, tensors = graph_tensors(DATASET)
    inputs = []
    for name in names:
        if name in tensors:
            inputs.append(tensors[name])
        elif name[0] == "P":
            inputs.append(sparse_from_coords((n,), [int(name[1:])]))
        elif name[0] == "V":
            inputs.append(sparse_from_coords((n,), []))
        else:
            inputs.append(sparse_from_coords((n, n), [], []))
    return tuple(inputs)


def ground_truth(query):
    """G-CARE's reference count for a query, e.g. "Petal_6/uf_Q_0_1"."""
    path = GCARE_DIR / "ground_truth" / DATASET / f"{query}.txt"
    return int(path.read_text().split()[0])


def _spec(query):
    expr, names = parse_query(GCARE_DIR / "queryset" / DATASET / f"{query}.txt")
    return make_spec(
        f"{DATASET}_{query.replace('/', '_')}".lower(),
        functools.partial(fl.einsum, expr),
        functools.partial(query_inputs, names),
        (BenchmarkCase(DATASET, (), "gcare"),),
    )


_root = GCARE_DIR / "queryset" / DATASET
_all = sorted(p.relative_to(_root).with_suffix("").as_posix() for p in _root.rglob("*.txt"))
SPECS = [_spec(query) for query in (QUERIES or _all)] if _root.exists() else []
