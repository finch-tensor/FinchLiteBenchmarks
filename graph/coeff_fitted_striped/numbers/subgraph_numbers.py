"""Computes the subgraph-matching numbers quoted in the paper and writes them
to subgraph_numbers.tex as LaTeX macros, so the paper never contains a hand-typed number.

Run from the repo root:  python graph/coeff_fitted_striped/numbers/subgraph_numbers.py
Speedup = Galley.jl run time / Crow's Nest run time (above 1: Crow's Nest is faster).
"""
import csv
import math


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def finished_times(rows):
    # {query: median run time in seconds} for queries that finished
    # (status "ok", or "unchecked" when there is no ground truth to compare with)
    times = {}
    for row in rows:
        if row["status"] in ("ok", "unchecked") and row["exec_median_s"]:
            seconds = float(row["exec_median_s"])
            if seconds > 0:
                times[row["query"]] = seconds
    return times


def geomean_speedup(galleyjl_csv, crowsnest_csv):
    # geometric mean of (Galley.jl time / Crow's Nest time) over the queries
    # that both systems finished
    galleyjl = finished_times(read_rows(galleyjl_csv))
    crowsnest = finished_times(read_rows(crowsnest_csv))
    ratios = [galleyjl[q] / crowsnest[q] for q in crowsnest if q in galleyjl]
    logs = [math.log(r) for r in ratios]
    return math.exp(sum(logs) / len(logs)), len(ratios)


def count_failed(csv_path):
    # (queries that timed out, ran out of memory or otherwise did not finish, all queries)
    rows = read_rows(csv_path)
    failed = [r for r in rows if r["status"] not in ("ok", "unchecked")]
    return len(failed), len(rows)


def write_macros(path, macros):
    with open(path, "w") as f:
        for name, value in macros.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (name, value))


def main():
    folder = "graph/coeff_fitted_striped/subgraph/"
    dblp_crowsnest = folder + "dblp_crowsnest/dblp_20261210_170604.csv"
    dblp_galleyjl = folder + "dblp_galleyjl/dblp_galleyjl_20261210_170730.csv"
    youtube_crowsnest = folder + "youtube_crowsnest/youtube_20261210_170645.csv"
    youtube_galleyjl = folder + "youtube_galleyjl/youtube_galleyjl_20261210_170730.csv"

    dblp_speedup, dblp_count = geomean_speedup(dblp_galleyjl, dblp_crowsnest)
    youtube_speedup, youtube_count = geomean_speedup(youtube_galleyjl, youtube_crowsnest)
    dblp_failed, dblp_total = count_failed(dblp_crowsnest)
    youtube_failed, youtube_total = count_failed(youtube_crowsnest)

    print("DBLP    speedup %.2f over %d queries" % (dblp_speedup, dblp_count))
    print("YouTube speedup %.2f over %d queries" % (youtube_speedup, youtube_count))
    print("Crow's Nest did not finish %d of %d queries"
          % (dblp_failed + youtube_failed, dblp_total + youtube_total))

    write_macros("subgraph_numbers.tex", {
        "speedupDBLP": "%.1f" % dblp_speedup,
        "speedupYouTube": "%.1f" % youtube_speedup,
        "queriesFailed": dblp_failed + youtube_failed,
        "queriesTotal": dblp_total + youtube_total,
    })


main()
