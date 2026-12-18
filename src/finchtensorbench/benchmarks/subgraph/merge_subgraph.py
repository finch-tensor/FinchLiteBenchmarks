"""Merge the shard CSVs of a sharded subgraph-matching run into one CSV per
system and dataset.

    pixi run python -m finchtensorbench.benchmarks.subgraph.merge_subgraph RUN_DIR

``run_subgraph.sh`` writes each Slurm array task's results to
``RUN_DIR/shards/<name>_s<I>of<N>.csv`` (``<name>`` is e.g. ``dblp`` or
``dblp_galleyjl``); this writes ``RUN_DIR/<name>.csv`` for each name, with
``plan_file`` paths made relative to ``RUN_DIR``.

It checks that every shard of every name is there, that no query appears
twice, and that each dataset's systems ran the same queries, and says which
hosts and CPU models the rows came from.  It exits non-zero if anything is
missing, after writing what there is, so an incomplete run is never mistaken
for a complete one.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SHARD = re.compile(r"^(?P<name>.+)_s(?P<index>\d+)of(?P<count>\d+)\.csv$")
GALLEY_SUFFIX = "_galleyjl"


def merge(run_dir: Path) -> list[str]:
    """Write the merged CSVs; return the problems found."""
    shards = defaultdict(dict)  # name -> {index: path}
    counts = defaultdict(set)  # name -> shard counts seen
    for path in sorted((run_dir / "shards").glob("*.csv")):
        match = SHARD.match(path.name)
        if match:
            name = match["name"]
            shards[name][int(match["index"])] = path
            counts[name].add(int(match["count"]))
    problems = []
    if not shards:
        return [f"no shard CSVs in {run_dir / 'shards'}"]
    queries = {}  # name -> set of (config, query)
    for name, by_index in sorted(shards.items()):
        if len(counts[name]) > 1:
            problems.append(f"{name}: shards of different counts {sorted(counts[name])}")
        count = max(counts[name])
        missing = sorted(set(range(count)) - set(by_index))
        if missing:
            problems.append(f"{name}: missing shards {missing} of {count}")
        # A task marks each shard it ran to the end with a .done file.
        cut = sorted(i for i, path in by_index.items()
                     if not path.with_suffix(".done").exists())
        if cut:
            problems.append(f"{name}: shards {cut} did not finish (time limit or crash); "
                            "their queries are only partly recorded")
        rows, fields = [], []
        for index in sorted(by_index):
            path = by_index[index]
            with path.open(newline="") as file:
                reader = csv.DictReader(file)
                fields += [f for f in reader.fieldnames or [] if f not in fields]
                for row in reader:
                    if row.get("plan_file"):
                        row["plan_file"] = f"shards/{row['plan_file']}"
                    rows.append(row)
        keys = Counter((r["config"], r["query"]) for r in rows)
        repeated = sorted(q for (_, q), n in keys.items() if n > 1)
        if repeated:
            problems.append(f"{name}: queries recorded more than once: {repeated[:5]}")
        queries[name] = {q for _, q in keys}
        out = run_dir / f"{name}.csv"
        with out.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        machines = Counter((r.get("host", "?"), r.get("cpu_model", "?")) for r in rows)
        print(f"{out}: {len(rows)} rows from {len(by_index)} of {count} shards")
        for (host, model), n in sorted(machines.items()):
            print(f"    {n:4} rows on {host} ({model})")
        models = {model for _, model in machines}
        if len(models) > 1:
            problems.append(f"{name}: rows from {len(models)} different CPU models "
                            f"({sorted(models)}); pin a node type with --constraint")
    # Each dataset's systems should have run the same queries.
    for name in queries:
        if name.endswith(GALLEY_SUFFIX):
            ours = name[: -len(GALLEY_SUFFIX)]
            if ours in queries and queries[ours] != queries[name]:
                only = sorted(queries[ours] ^ queries[name])
                problems.append(f"{ours} and {name} ran different queries, e.g. {only[:5]}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    problems = merge(args.run_dir)
    for problem in problems:
        print(f"INCOMPLETE: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
