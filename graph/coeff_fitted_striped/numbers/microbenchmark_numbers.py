import csv
from statistics import median


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def times_at(rows, benchmark, implementation=""):
    return [float(row["seconds"]) for row in rows
            if row["benchmark"] == benchmark and row.get("implementation", "") == implementation]


def medians(rows, benchmark, point_column, implementation=""):
    times = {}
    for row in rows:
        if row["benchmark"] == benchmark and row.get("implementation", "") == implementation:
            times.setdefault(float(row[point_column]), []).append(float(row["seconds"]))
    return {point: median(values) for point, values in times.items()}


def norm_medians(rows):
    return {n: median(times_at(rows, f"features_{n}")) for n in range(1, 9)}


def ratios(ours, theirs):
    return {point: theirs[point] / ours[point] for point in ours if point in theirs}


def print_ratios(title, ours, tables):
    print(title)
    for point in sorted(ours):
        cells = [f"{name} {table[point]:.2f}" for name, table in tables.items() if point in table]
        print(f"  {point:g}  {ours[point] * 1000:.2f} ms   " + ", ".join(cells))


def switch_point(gains):
    switch = None
    for k in sorted(gains, reverse=True):
        if gains[k] <= 1:
            break
        switch = k
    return switch


def write_macros(path, values):
    with open(path, "w") as f:
        for name, value in values.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


def main():
    crows = read_rows("graph/coeff_fitted_striped/finch_fitted_striped.csv")
    names = ("galley", "scorch", "sparseauto")
    rows = {name: read_rows(f"graph/coeff_fitted_striped/{name}_result.csv") for name in names}
    tables = {}
    for benchmark in ("sddmm", "chain"):
        ours = medians(crows, benchmark, "density")
        tables[benchmark] = {name: ratios(ours, medians(rows[name], benchmark, "density"))
                             for name in names}
        print_ratios(benchmark + " (other time / Crow's Nest time; above 1 = Crow's Nest faster)",
                     ours, tables[benchmark])
    enabled = medians(crows, "gustavson", "active_k", "Workspace enabled")
    disabled = medians(crows, "outer", "active_k", "Workspace disabled")
    spgemm = {"disabled": ratios(enabled, disabled)}
    for name in ("galley", "scorch"):
        spgemm[name] = ratios(enabled, medians(rows[name], "spgemm", "active_k"))
    print_ratios("spgemm, Crow's Nest = workspace enabled (other time / enabled time)",
                 enabled, spgemm)
    ours = norm_medians(crows)
    norms = {name: ratios(ours, norm_medians(rows[name])) for name in ("galley", "scorch")}
    print_ratios("norms, x = number of norms (other time / Crow's Nest time)", ours, norms)
    growth = {"normsCrowsNestGrowth": ours[8] / ours[1]}
    for name in ("galley", "scorch"):
        growth["norms" + name.title() + "Growth"] = (
            norms[name][8] * ours[8] / (norms[name][1] * ours[1]))
    sddmm = tables["sddmm"]
    chain = tables["chain"]
    both = list(sddmm["galley"].values()) + list(sddmm["sparseauto"].values())
    top = max(chain["galley"])
    switch = switch_point(spgemm["disabled"])
    values = {
        "sddmmLow": f"{min(both):.0f}",
        "sddmmHigh": f"{max(both):.0f}",
        "sddmmScorchSlower": f"{1 / min(sddmm['scorch'].values()):.1f}",
        "chainGalleyLoss": f"{1 / chain['galley'][top]:.1f}",
        "chainSparseAutoLoss": f"{1 / chain['sparseauto'][top]:.1f}",
        "spgemmNoGainUpTo": f"{max(k for k in spgemm['disabled'] if k < switch):g}",
        "spgemmSwitch": f"{switch:g}",
        "spgemmGain": f"{max(spgemm['disabled'].values()):.1f}",
        "normsScorchWinsFrom": f"{switch_point(norms['scorch']):g}",
    }
    for name, value in growth.items():
        values[name] = f"{value:.1f}"
    write_macros("microbenchmark_data.tex", values)


main()
