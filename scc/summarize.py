"""Summarize all aids result CSVs per loop/logic pair: wins, typical slowdown, failures."""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "src/finchlitebench/benchmarks/autoschedule/results"
LOOPS = ("default", "greedy", "bfs", "dfs")
LOGICS = ("default", "galley-greedy", "galley-bfs", "galley-dfs")


def query_medians(mode):
    """{query: {(loop, logic): median seconds}}, using each query's latest CSV."""
    latest = {}
    for path in sorted(RESULTS.glob("aids_*_raw.csv")):
        latest[path.name.rsplit("_", 3)[0]] = path
    medians = {}
    for query, path in latest.items():
        times = defaultdict(list)
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["mode"] == mode:
                    times[row["loop"], row["logic"]].append(float(row["pipeline_s"]))
        if times:
            medians[query] = {pair: statistics.median(v) for pair, v in times.items()}
    return medians


for mode in ("end-to-end", "scheduler"):
    medians = query_medians(mode)
    wins, finished = np.zeros((4, 4)), np.zeros((4, 4))
    slowdowns = defaultdict(list)
    for times in medians.values():
        best = min(times.values())
        for (loop, logic), seconds in times.items():
            i, j = LOOPS.index(loop), LOGICS.index(logic)
            finished[i, j] += 1
            wins[i, j] += seconds == best
            slowdowns[i, j].append(seconds / best)
    geomean = np.full((4, 4), np.nan)
    for (i, j), values in slowdowns.items():
        geomean[i, j] = float(np.exp(np.mean(np.log(values))))

    with (Path(__file__).parent / f"summary_{mode}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["loop", "logic", "queries_finished", "wins", "geomean_slowdown"])
        for i, loop in enumerate(LOOPS):
            for j, logic in enumerate(LOGICS):
                writer.writerow([loop, logic, int(finished[i, j]), int(wins[i, j]), geomean[i, j]])

    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    image = ax.imshow(geomean, cmap="viridis_r")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{geomean[i, j]:.2f}x\n{int(wins[i, j])} wins\n"
                    f"{int(finished[i, j])}/{len(medians)} ran",
                    ha="center", va="center", fontsize=8, color="white")
    ax.set_xticks(range(4), LOGICS)
    ax.set_yticks(range(4), LOOPS)
    ax.set_xlabel("logic orderer")
    ax.set_ylabel("loop orderer")
    ax.set_title(f"aids, {mode}: slowdown vs. fastest pair (geometric mean), {len(medians)} queries")
    fig.colorbar(image, label="geometric-mean slowdown")
    fig.savefig(Path(__file__).parent / f"summary_{mode}.png", dpi=150)
    print(f"{mode}: {len(medians)} queries summarized")
