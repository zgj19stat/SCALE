"""Degree model check of Theorems 4 and 5: macros DM/*, table tables/degree-model.tex.

    python paper/degree_model.py

Reads results/degree_model/n{N}.csv.gz and writes paper/values/degree_model.tex and paper/tables/degree-model.tex.
"""
import csv
import gzip
from math import log, sqrt
from pathlib import Path

import numpy as np
from latex import table

ROOT = Path(__file__).resolve().parent.parent
SIZES = (500, 1000, 2000, 4000)
METHODS = (("scale", "SCALE"), ("uniform", "Uniform"))
EVALUATION = 10


def mean_degree(n):
    return 3 * sqrt(n) + n**-.25


def load(n):
    with gzip.open(ROOT / "results" / "degree_model" / f"n{n}.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for method, _ in METHODS:
        selected = sorted((r for r in rows if r["method"] == method), key=lambda r: int(r["replication"]))
        assert [int(r["replication"]) for r in selected] == list(range(1, len(selected) + 1)), (n, method)
        out[method] = {k: np.array([float(r[k]) for r in selected]) for k in selected[0] if k not in ("method",)}
    assert len({len(v["n"]) for v in out.values()}) == 1
    return out


def main():
    values, lines = {}, []
    for n in SIZES:
        data, d = load(n), mean_degree(n)
        reps = len(data["scale"]["n"])
        values[f"DM/n{n}/reps"] = f"{reps:,}".replace(",", "{,}")
        values[f"DM/n{n}/d"] = f"{d:.1f}"
        best_time = min(round(data[m]["seconds"].mean(), 2) for m, _ in METHODS)
        best_error = min(round(data[m]["max_error"].mean(), 3) for m, _ in METHODS)
        best_se = min(round(data[m]["se_ratio"].mean(), 3) for m, _ in METHODS)
        best_fraction = max(data[m]["min_fraction"].mean() for m, _ in METHODS)
        for j, (method, label) in enumerate(METHODS):
            x, k = data[method], f"DM/n{n}/{method}"
            z = np.stack([x[f"z{i}"] for i in range(1, EVALUATION + 1)], 1)
            cover = 100 * (np.abs(z) <= 1.959963984540054).mean(0)
            values[f"{k}/error"] = f"{x['max_error'].mean():.3f}"
            values[f"{k}/errorSE"] = f"{1000 * x['max_error'].std(ddof=1) / sqrt(reps):.1f}"
            values[f"{k}/scaled"] = f"{x['max_error'].mean() / sqrt(log(n) / d):.2f}"
            values[f"{k}/cover"] = f"{100 * x['covered_share'].mean():.1f}"
            values[f"{k}/coverlo"], values[f"{k}/coverhi"] = f"{cover.min():.1f}", f"{cover.max():.1f}"
            values[f"{k}/se"] = f"{x['se_ratio'].mean():.3f}"
            values[f"{k}/semax"] = f"{x['se_ratio'].max():.3f}"
            values[f"{k}/pilots"] = str(int((x["pilot_fallbacks"] > 0).sum()))
            values[f"{k}/finals"] = str(int(x["final_fallback"].sum()))
            values[f"{k}/seconds"] = f"{x['seconds'].mean():.2f}"
            values[f"{k}/fraction"] = f"{x['min_fraction'].mean():.3f}"
            values[f"{k}/edge5vertex"] = f"{100 * x['covered_vertex_5'].mean():.1f}"
            for m in (2, 3, 4, 5):
                values[f"{k}/edge{m}"] = f"{100 * x[f'covered_{m}'].mean():.1f}"
            corr = np.corrcoef(z.T)
            values[f"{k}/corr"] = f"{np.abs(corr[np.triu_indices(EVALUATION, 1)]).max():.3f}"
            bold = lambda key, on: f"$\\mathbf{{\\Vsim{{{key}}}}}$" if on else f"$\\Vsim{{{key}}}$"
            first = f"{n:,}".replace(",", "{,}") if j == 0 else ""
            degree = f"$\\Vsim{{DM/n{n}/d}}$" if j == 0 else ""
            error = bold(f"{k}/error", round(x["max_error"].mean(), 3) == best_error)
            se = bold(f"{k}/se", round(x["se_ratio"].mean(), 3) == best_se)
            fraction = bold(f"{k}/fraction", x["min_fraction"].mean() == best_fraction)
            time = bold(f"{k}/seconds", round(x["seconds"].mean(), 2) == best_time)
            lines.append(f"{first} & {degree} & {label} & {error}\\,(\\Vsim{{{k}/errorSE}}) & $\\Vsim{{{k}/scaled}}$ & "
                         f"$\\Vsim{{{k}/cover}}$ & \\Vsim{{{k}/coverlo}}--\\Vsim{{{k}/coverhi}} & "
                         f"{se} & {fraction} & "
                         f"{time}\\\\")
        if n != SIZES[-1]:
            lines.append("\\addlinespace[2pt]")
        print(n, reps, {k.split("/", 2)[2]: v for k, v in values.items() if k.startswith(f"DM/n{n}/")})
    same = len({values[f"DM/n{n}/reps"] for n in SIZES}) == 1
    reps = "We use \\Vsim{DM/n500/reps} replications at each size." if same else (
        "We use \\Vsim{DM/n500/reps} replications at each size below $4{,}000$ and \\Vsim{DM/n4000/reps} at $n=4{,}000$.")
    caption = ("Vertex intervals under the degree model.", reps + " The largest error is the mean of "
               "$\\max_i|\\widehat\\alpha_i-\\alpha_i^*|$, with its Monte Carlo standard error in units of $10^{-3}$, and the "
               "scaled error divides this mean by $(\\log n/d_n)^{1/2}$. Coverage of nominal 95\\% intervals averages over all "
               "vertices, and the range is over ten fixed vertices. The standard error (SE) ratio divides the "
               "fitted standard error by the full-likelihood standard error at the true parameters and averages over vertices. "
               "The smallest $f_e$ is the minimum over all possible hyperedges of orders three through five, "
               "using the complete sampling intensity, including the uniform component of SCALE, averaged over replications. Up to four replications ran at a time. Bold marks the better mean.")
    (ROOT / "paper" / "tables" / "degree-model.tex").write_text(table(
        "tab:degree-model", *caption, "rrlrrrrrrr",
        "$n$ & $d_n$ & Method & Largest error & Scaled & Coverage (\\%) & Range (\\%) & SE ratio & Smallest $f_e$ & "
        "Time (s)\\\\", lines, sep="3pt", size="footnotesize"))
    for name, key, take in (("coverlow", "cover", min), ("coverhigh", "cover", max), ("semax", "se", max),
                            ("scaledlow", "scaled", min), ("scaledhigh", "scaled", max)):
        for method, _ in METHODS:
            values[f"DM/{method}/{name}"] = take((values[f"DM/n{n}/{method}/{key}"] for n in SIZES), key=float)
    edges = [values[f"DM/n{n}/scale/edge{m}"] for n in SIZES for m in (2, 3, 4, 5)]
    values["DM/scale/edgelow"], values["DM/scale/edgehigh"] = min(edges, key=float), max(edges, key=float)
    (ROOT / "paper" / "values" / "degree_model.tex").write_text(
        "% Generated by paper/degree_model.py from results/degree_model. Do not edit.\n" +
        "".join(f"\\expandafter\\def\\csname VSim@{k}\\endcsname{{{v}}}\n" for k, v in sorted(values.items())))


if __name__ == "__main__":
    main()
