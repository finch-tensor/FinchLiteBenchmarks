"""Tests for splitting a subgraph-matching run into Slurm array shards and
merging the shards back together."""

import argparse
import csv

import pytest

from finchtensorbench.benchmarks.subgraph import merge_subgraph
from finchtensorbench.benchmarks.subgraph.results import parse_shard, shard_of


def test_parse_shard():
    assert parse_shard("0/1") == (0, 1)
    assert parse_shard("11/12") == (11, 12)
    for bad in ("12/12", "-1/4", "1/0", "3", "a/b", "1/2/3"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_shard(bad)


@pytest.mark.parametrize("count", [1, 3, 7, 12, 120, 200])
def test_shards_partition_the_queries(count):
    queries = [f"q{i}" for i in range(120)]
    shards = [shard_of(queries, (i, count)) for i in range(count)]
    # Every query in exactly one shard, and the shards within one of each other in size.
    assert sorted(q for shard in shards for q in shard) == sorted(queries)
    sizes = [len(shard) for shard in shards]
    assert max(sizes) - min(sizes) <= 1
    assert shard_of(queries, None) == queries


FIELDS = ["dataset", "config", "query", "status", "plan_file", "host", "cpu_model"]


def write_shard(folder, name, index, count, queries, done=True, model="Xeon"):
    path = folder / f"{name}_s{index}of{count}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for query in queries:
            writer.writerow({"dataset": "dblp", "config": "galley-lp", "query": query,
                             "status": "ok", "plan_file": f"{path.stem}_plans/{query}.txt",
                             "host": f"node{index}", "cpu_model": model})
    if done:
        path.with_suffix(".done").touch()


def run(tmp_path, *shards):
    folder = tmp_path / "shards"
    folder.mkdir()
    for shard in shards:
        write_shard(folder, *shard)
    return merge_subgraph.merge(tmp_path)


def test_merge_complete(tmp_path):
    problems = run(tmp_path, ("dblp", 0, 2, ["a", "c"]), ("dblp", 1, 2, ["b", "d"]),
                   ("dblp_galleyjl", 0, 2, ["a", "c"]), ("dblp_galleyjl", 1, 2, ["b", "d"]))
    assert problems == []
    with (tmp_path / "dblp.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [r["query"] for r in rows] == ["a", "c", "b", "d"]
    # plan_file paths are relative to the run directory, where the merged CSV is.
    assert rows[0]["plan_file"] == "shards/dblp_s0of2_plans/a.txt"
    assert (tmp_path / "dblp_galleyjl.csv").exists()


def test_merge_reports_missing_and_cut_shards(tmp_path):
    problems = run(tmp_path, ("dblp", 0, 3, ["a"]), ("dblp", 2, 3, ["c"], False))
    assert any("missing shards [1] of 3" in p for p in problems)
    assert any("shards [2] did not finish" in p for p in problems)
    # What there is still gets merged.
    assert (tmp_path / "dblp.csv").exists()


def test_merge_reports_systems_on_different_queries(tmp_path):
    problems = run(tmp_path, ("dblp", 0, 1, ["a", "b"]), ("dblp_galleyjl", 0, 1, ["a"]))
    assert any("ran different queries" in p for p in problems)


def test_merge_reports_mixed_node_types(tmp_path):
    problems = run(tmp_path, ("dblp", 0, 2, ["a"], True, "Xeon"),
                   ("dblp", 1, 2, ["b"], True, "EPYC"))
    assert any("different CPU models" in p for p in problems)


def test_merge_reports_repeated_queries(tmp_path):
    problems = run(tmp_path, ("dblp", 0, 2, ["a"]), ("dblp", 1, 2, ["a"]))
    assert any("more than once" in p for p in problems)
