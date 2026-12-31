"""Coverage of the intervals from the SCALE fit, and the degree model: two tables and their macros."""
from math import log, sqrt

import numpy as np

from common import integer, read, row, scientific, select, size, write

Z95 = 1.959963984540054
REPLICATIONS = 500
DEGREE_SIZES = (500, 1000, 2000, 4000)


def interval_length(x):
    return f"{x:.4f}" if x >= 1e-3 else scientific(x, 2)


def coverage():
    data = read("coverage/intervals")
    covered, length = ([f"{name}{i}" for i in range(1, 11)] for name in ("covered", "length"))
    parameters = [("alpha", "$\\alpha_i$"), ("z1", "$z_{i1}$"), ("z2", "$z_{i2}$")]
    parameters += [(f"p{m}", f"$p_e$, order {m}") for m in (2, 3, 4, 5)]
    lines, means = [], []
    for parameter, label in parameters:
        cells = []
        for n in (2000, 5000):
            part = select(data, n=n, parameter=parameter)
            if part.replication.nunique() != REPLICATIONS or len(part) != REPLICATIONS:
                raise ValueError(f"incomplete replications for {parameter} at n = {n}")
            rate = 100 * part[covered].mean()
            means.append(rate.mean())
            cells += [f"{rate.mean():.1f}", f"{rate.min():.1f}--{rate.max():.1f}",
                      f"${interval_length(part[length].to_numpy().mean())}$"]
        lines.append(row(label, *cells))
    write("coverage", "tab:coverage", "Coverage of nominal 95\\% intervals from the SCALE fit.",
          "For each parameter, coverage is averaged over ten vertices or possible hyperedges fixed in advance and 500 "
          "replications, and the range is over the ten. Length is the mean length of the intervals.",
          "lrrrrrr",
          " & \\multicolumn{3}{c}{$n=2{,}000$} & \\multicolumn{3}{c}{$n=5{,}000$}\\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
          + row("Parameter", *["Coverage (\\%) & Range & Length"] * 2), lines)
    fits = read("coverage/replications")
    if not (fits.converged == 1).all() or (fits.singular != 0).any():
        raise ValueError("a fit did not converge or has singular information")
    time = fits.groupby("n")[["seconds", "seconds_with_information"]].mean()
    out = {"S4/cover/lo": f"{min(means):.1f}", "S4/cover/hi": f"{max(means):.1f}"}
    for n, key in ((2000, "small"), (5000, "large")):
        out[f"S4/cover/extra/{key}"] = f"{time.seconds_with_information[n] - time.seconds[n]:.1f}"
        out[f"S4/cover/fit/{key}"] = f"{time.seconds[n]:.1f}"
    return out


def degree_model():
    data = read(*(f"degree_model/n{n}" for n in DEGREE_SIZES))
    labels = dict(scale="SCALE", orderwise="Order-by-order", uniform="Uniform")
    scaled, share, ratio, lines = {}, {}, {}, []
    for n in DEGREE_SIZES:
        degree = 3 * sqrt(n) + n**-.25
        parts = {m: select(data, n=n, method=m) for m in labels}
        if any(len(x) != 1000 for x in parts.values()):
            raise ValueError(f"incomplete replications at n = {n}")
        if any(x[c].mean() < parts["scale"][c].mean() for x in parts.values() for c in ("max_error", "se_ratio")):
            raise ValueError("SCALE does not have the smallest error and standard error ratio")
        for method, x in parts.items():
            fixed = 100 * (np.abs(x[[f"z{i}" for i in range(1, 11)]]) <= Z95).mean()
            scaled[method, n] = x.max_error.mean() / sqrt(log(n) / degree)
            share[method, n], ratio[method, n] = 100 * x.covered_share.mean(), x.se_ratio.mean()
            first = method == "scale"
            bold = "$\\mathbf{{{:.3f}}}$" if first else "${:.3f}$"
            lines.append(row(size(n) if first else "", f"{degree:.1f}" if first else "", labels[method],
                             bold.format(x.max_error.mean()) + f"\\,({1000 * x.max_error.sem():.1f})",
                             f"${scaled[method, n]:.2f}$", f"${share[method, n]:.1f}$",
                             f"{fixed.min():.1f}--{fixed.max():.1f}", bold.format(ratio[method, n]),
                             "1.000" if first else f"{x.min_fraction.mean():.3f}"))
        lines.append("\\addlinespace[2pt]")
    write("degree-model", "tab:degree-model", "Vertex intervals under the degree model.",
          f"Each size has {integer(1000)} replications. The largest error is the mean of "
          "$\\max_i|\\widehat\\alpha_i-\\alpha_i^*|$, with its Monte Carlo standard error in units of $10^{-3}$, and "
          "the scaled error divides this mean by $(\\log n/d_n)^{1/2}$. Coverage of nominal 95\\% intervals averages "
          "over all vertices, and the range is over ten fixed vertices. The standard error (SE) ratio divides the "
          "fitted standard error by the one from the full information at the true parameters and averages over "
          "vertices. The smallest $f_e$ is the minimum retention over all possible hyperedges of orders three through "
          "five, averaged over replications. Bold marks the smallest error and SE ratio at each size.",
          "rrlrrrrrr",
          row("$n$", "$d_n$", "Method", "Largest error", "Scaled", "Coverage (\\%)", "Range (\\%)", "SE ratio",
              "Smallest $f_e$"), lines[:-1], size="\\footnotesize", sep="3pt")

    def bounds(values, method):
        x = [values[method, n] for n in DEGREE_SIZES]
        return min(x), max(x)

    out = dict(zip(("S4/degree/scaledlow", "S4/degree/scaledhigh"), (f"{x:.2f}" for x in bounds(scaled, "scale"))))
    out |= dict(zip(("S4/degree/coverlow", "S4/degree/coverhigh"), (f"{x:.1f}" for x in bounds(share, "scale"))))
    for method in labels:
        for end, x in zip(("selow", "sehigh"), bounds(ratio, method)):
            out[f"S4/degree/{method}/{end}"] = f"{x:.3f}"
    small = select(data, n=500, method="scale")
    return out | {"S4/degree/edge5vertex": f"{100 * small.covered_vertex_5.mean():.1f}",
                  "S4/degree/edge5": f"{100 * small.covered_5.mean():.1f}"}


def main():
    return coverage() | degree_model()
