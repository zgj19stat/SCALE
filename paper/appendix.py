"""Numeric macros and tables of the appendix experiments, generated from results/.

    python paper/appendix.py

Reads results/{coverage,rank_four,degree,one_step,pilots}/ and writes paper/values/appendix.tex and
paper/tables/{coverage,rank-four,degree,pilots}.tex. Errors have three decimals and their Monte Carlo standard
errors are in units of 10^-3; times and their standard errors are in seconds with two decimals.
"""
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from latex import table

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "paper"
V = {}


# ---------------------------------------------------------------- reading and formatting
def read(path):
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def by_method(rows, **match):
    """Rows matching the given fields, grouped by method and sorted by graph."""
    out = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in match.items()):
            out[r["method"]].append(r)
    for m, rs in out.items():
        rs.sort(key=lambda r: int(r["graph"]))
        assert [int(r["graph"]) for r in rs] == list(range(1, len(rs) + 1)), m
    return out


def mean_se(x):
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


def sci(x, digits=2):
    e = int(np.floor(np.log10(abs(x))))
    return f"{x / 10**e:.{digits}f}\\times10^{{{e}}}"


def err(x):
    """An error: three decimals, scientific notation from 1,000 on."""
    return sci(x) if abs(x) >= 1000 else f"{x:.3f}"


def err_se(x):
    """A standard error of a mean error, in units of 10^-3."""
    y = 1000 * x
    return sci(y, 1) if abs(y) >= 1000 else f"{y:.1f}"


def sec(x):
    return f"{x:.2f}"


def ratio(x):
    """A ratio of means: two decimals, scientific notation below 0.01 and from 1,000 on."""
    return sci(x, 1) if (abs(x) >= 1000 or abs(x) < .01) else f"{x:.2f}"


def group(n):
    """An integer with thousands separators as in 1{,}000."""
    return f"{n:,}".replace(",", "{,}")


def int_digits(text):
    m = re.fullmatch(r"-?(\d+)(?:\.\d+)?", text)
    return len(m[1]) if m else None


def se_pads(texts):
    """Phantom zeros that align the standard errors of one column on the decimal point."""
    widths = [int_digits(t) for t in texts]
    top = max([w for w in widths if w is not None], default=0)
    return ["" if w is None or w == top else f"\\phantom{{{'0' * (top - w)}}}" for w in widths]


def aligned(keys, suffix="SE"):
    return dict(zip(keys, se_pads([V[k + suffix] for k in keys])))


def best_flags(texts):
    """Bold the smallest displayed value of a column within a setting."""
    keyed = [float(t.replace("\\times10^{", "e").replace("}", "")) for t in texts]
    return [k == min(keyed) for k in keyed]


def mse(key, bold=False, pad="", suffix="SE"):
    value = f"\\mathbf{{\\Vsim{{{key}}}}}" if bold else f"\\Vsim{{{key}}}"
    return f"${value}\\,{pad}(\\Vsim{{{key}{suffix}}})$"


def method_rows(methods, labels, prefix, keys, flags, pads, first=None):
    lines = []
    for j, (m, label) in enumerate(zip(methods, labels)):
        cells = [mse(f"{prefix}/{m}/{k}", flags[k][j], pads[k][f"{prefix}/{m}/{k}"]) for k in keys]
        lead = "" if first is None else (first if j == 0 else "") + " & "
        lines.append(lead + f"{label} & " + " & ".join(cells) + "\\\\")
    return lines


# ---------------------------------------------------------------- rank four
def rank_four():
    rows = by_method(read(RESULTS / "rank_four" / "records.csv.gz"))
    methods = ("mc144", "mc576", "grid6", "uniform")
    labels = ("SCALE, 144 nodes", "SCALE, 576 nodes", "SCALE, product rule", "Uniform")
    keys = ("rrmse", "rrmse9", "position_rmse", "seconds")
    s = {}
    for m in methods:
        assert len(rows[m]) == 100
        for k in keys:
            s[m, k] = mean_se(column(rows[m], k))
            V[f"Rank/{m}/{k}"] = sec(s[m, k][0]) if k == "seconds" else err(s[m, k][0])
            V[f"Rank/{m}/{k}SE"] = sec(s[m, k][1]) if k == "seconds" else err_se(s[m, k][1])
    V["Rank/uniform/wins"] = str(int(np.sum(column(rows["mc144"], "rrmse") < column(rows["uniform"], "rrmse"))))
    V["Rank/ratio"] = ratio(s["mc144", "rrmse"][0] / s["uniform", "rrmse"][0])
    V["Rank/ratio9"] = ratio(s["mc144", "rrmse9"][0] / s["uniform", "rrmse9"][0])
    flags = {k: best_flags([V[f"Rank/{m}/{k}"] for m in methods]) for k in keys}
    pads = {k: aligned([f"Rank/{m}/{k}" for m in methods]) for k in keys}
    (OUT / "tables" / "rank-four.tex").write_text(table(
        "tab:rank-four", "Recovery with dimension $r=4$ for orders two through nine at $n=10^4$.",
        "We use 100 paired graphs. SCALE uses 144 or 576 Monte Carlo nodes or a $6^4$-node Gauss--Hermite "
        "product rule. Uniform denotes uniform sampling with offsets. Parentheses give Monte Carlo standard "
        "errors ($10^{-3}$ units for errors, seconds for time). Bold marks the smallest mean in each column.",
        "lrrrr",
        "Method & Pooled rRMSE & $\\mathrm{rRMSE}_9$ & Position RMSE & Time (s)\\\\",
        method_rows(methods, labels, "Rank", keys, flags, pads), place="t"))


# ---------------------------------------------------------------- one-step estimator at n = 10^4
def one_step():
    records = read(RESULTS / "one_step" / "records.csv.gz")
    lows = []
    for setting in ("regular", "weak"):
        rows = by_method(records, setting=setting)
        step = column(rows["scale_step"], "seconds") - column(rows["scale"], "seconds")
        change = np.abs(column(rows["scale_step"], "rrmse") - column(rows["scale"], "rrmse"))
        V[f"Step/{setting}/seconds"] = sec(np.mean(step))
        V[f"Step/{setting}/change"] = sci(float(np.max(change)), 1)
        lows += [float(np.min(column(rows[m], "rrmse"))) for m in ("spectral_corrected_step", "dyadic_corrected_step")]
    V["Step/divergent"] = err(min(lows))


# ---------------------------------------------------------------- degree heterogeneity
def degree():
    records = read(RESULTS / "degree" / "records.csv.gz")
    # Design of experiments/degree/run.py: n, orders, budget ratio, evaluation draws per order and the first
    # order whose denominator was reestimated at the larger standard deviation.
    V.update({"Cthree/n": group(10000), "Cthree/first": "2", "Cthree/last": "9", "Cthree/budget": "4",
              "Cthree/draws": group(1_000_000), "Cthree/cut": "6"})
    methods, labels = ("scale", "seed", "uniform"), ("SCALE", "Seed completion", "Uniform")
    keys = ("rrmse", "rrmse9", "position_rmse", "seconds")
    blocks = []
    for sd in ("sd0", "sd1"):
        rows = by_method(records, setting=sd)
        V[f"Cthree/{sd}/sd"] = rows["scale"][0]["degree_sd"]
        V["Cthree/graphs"] = str(len(rows["scale"]))
        s = {}
        for m in methods:
            for k in keys:
                s[m, k] = mean_se(column(rows[m], k))
                # Standard errors of errors stay in plain notation here, as in the table.
                V[f"Cthree/{sd}/{m}/{k}"] = sec(s[m, k][0]) if k == "seconds" else f"{s[m, k][0]:.3f}"
                V[f"Cthree/{sd}/{m}/{k}SE"] = sec(s[m, k][1]) if k == "seconds" else f"{1000 * s[m, k][1]:.1f}"
        V[f"Cthree/{sd}/ratio"] = ratio(s["scale", "rrmse"][0] / s["uniform", "rrmse"][0])
        blocks.append((sd, {k: best_flags([V[f"Cthree/{sd}/{m}/{k}"] for m in methods]) for k in keys}))
    pads = {k: aligned([f"Cthree/{sd}/{m}/{k}" for sd, _ in blocks for m in methods]) for k in keys}
    lines = []
    for i, (sd, flags) in enumerate(blocks):
        if i:
            lines.append("\\addlinespace[3pt]")
        lines += method_rows(methods, labels, f"Cthree/{sd}", keys, flags, pads, first=f"\\Vsim{{Cthree/{sd}/sd}}")
    (OUT / "tables" / "degree.tex").write_text(table(
        "tab:degree", "Recovery under degree heterogeneity for orders two through nine at $n=10^4$.",
        "For each standard deviation (SD) of the degree parameters, we use \\Vsim{Cthree/graphs} paired "
        "graphs. At SD \\Vsim{Cthree/sd1/sd}, errors at orders \\Vsim{Cthree/cut} through \\Vsim{Cthree/last} "
        "use reestimated denominators. Uniform denotes uniform sampling with offsets. Parentheses give Monte "
        "Carlo standard errors ($10^{-3}$ units for errors, seconds for time). Bold marks the smallest mean in "
        "each column within each SD.",
        "llrrrr",
        "SD & Method & Pooled rRMSE & $\\mathrm{rRMSE}_{\\Vsim{Cthree/last}}$ & Position RMSE & Time (s)\\\\", lines))


# ---------------------------------------------------------------- fixed and refitted pilots
def wide(x, digits):
    """Values from 10^4 on in the wide notation of the pilot table, others with the given decimals."""
    if abs(x) >= 1e4:
        e = int(np.floor(np.log10(abs(x))))
        return f"\\ensuremath{{{x / 10**e:.2f}\\times 10^{{{e}}}}}"
    return err(x) if digits == 3 else f"{x:.{digits}f}"


def shown(text):
    """The number a displayed value stands for."""
    m = re.fullmatch(r"(?:\\ensuremath\{)?(-?[\d.]+)(?:\\times ?10\^\{(-?\d+)\})?\}?", text)
    return float(m[1]) * 10 ** int(m[2] or 0)


def pilots():
    records = read(RESULTS / "pilots" / "records.csv.gz")
    methods = ("scale_refit", "scale_fixed", "seed_refit", "seed_fixed")
    labels = ("SCALE, refitted", "SCALE, fixed", "Seed completion, refitted", "Seed completion, fixed")
    keys = ("rrmse", "rrmse9", "position_rmse")
    titles = dict(regular="Regular dyadic participation", weak="Weak dyadic participation")
    lines, blocks = [], []
    for setting in ("regular", "weak"):
        rows = by_method(records, setting=setting)
        V["C-5/size"] = str(len(rows["scale_refit"]))
        s = {}
        for m in methods:
            for k in keys:
                s[m, k] = mean_se(column(rows[m], k))
                V[f"C-5/{setting}/{m}/{k}"] = wide(s[m, k][0], 3)
                V[f"C-5/{setting}/{m}/{k}SE"] = wide(1000 * s[m, k][1], 1)
            # Fitting times from refitting the four methods of each graph on one host.
            t = mean_se(column(rows[m], "seconds"))
            V[f"Pilot/{setting}/{m}/seconds"], V[f"Pilot/{setting}/{m}/secondsSE"] = sec(t[0]), sec(t[1])
        V[f"pilot-{setting}"] = ratio(s["scale_refit", "rrmse"][0] / s["scale_fixed", "rrmse"][0])
        V[f"seed-pilot-{setting}"] = ratio(s["seed_refit", "rrmse"][0] / s["seed_fixed", "rrmse"][0])
        flags = {k: best_flags([err(shown(V[f"C-5/{setting}/{m}/{k}"])) for m in methods]) for k in keys}
        flags["seconds"] = best_flags([V[f"Pilot/{setting}/{m}/seconds"] for m in methods])
        blocks.append((setting, flags))
    pads = {k: aligned([f"C-5/{c}/{m}/{k}" for c, _ in blocks for m in methods]) for k in keys}
    pads["seconds"] = aligned([f"Pilot/{c}/{m}/seconds" for c, _ in blocks for m in methods])
    for i, (setting, flags) in enumerate(blocks):
        if i:
            lines.append("\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\itshape {titles[setting]}}}\\\\")
        for j, (m, label) in enumerate(zip(methods, labels)):
            cells = [mse(f"C-5/{setting}/{m}/{k}", flags[k][j], pads[k][f"C-5/{setting}/{m}/{k}"]) for k in keys]
            cells.append(mse(f"Pilot/{setting}/{m}/seconds", flags["seconds"][j],
                             pads["seconds"][f"Pilot/{setting}/{m}/seconds"]))
            lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
    (OUT / "tables" / "pilots.tex").write_text(table(
        "tab:pilots", "Fixed and refitted pilots for orders two through nine at $n=10^4$.",
        "Each setting uses \\Vsim{C-5/size} paired graphs. Time includes the dyadic pilot and all refits. We "
        "reestimated the squared error numerators of all rows at each order. The refitted rows use the fits in "
        "Table~\\ref{M-tab:all-orders}, where the original numerators give slightly different errors. "
        "Parentheses give Monte Carlo standard errors ($10^{-3}$ units for errors, seconds for time). Bold "
        "marks the smallest mean in each column within each setting.",
        "lrrrr",
        "Method & Pooled rRMSE & $\\mathrm{rRMSE}_9$ & Position RMSE & Time (s)\\\\", lines, sep="3pt", size="footnotesize"))


# ---------------------------------------------------------------- coverage of the one-step intervals
CV_CELLS = ((2000, 4), (2000, 16), (5000, 4), (5000, 16))
CV_DETAIL = (  # table number, parameter of the records, key part and row label of each detail table
    (0, (("alpha", 0, "Decile {i}"),), "the degree parameter $\\alpha_i$", "Vertex"),
    (1, (("z1", 1, "$z_{{i1}}$, decile {i}"), ("z2", 2, "$z_{{i2}}$, decile {i}")),
     "the latent position coordinates", "Vertex"),
    (2, (("p2", 2, "2, {q}\\%"), ("p3", 3, "3, {q}\\%")), "$p_e$ at orders two and three", "Order, percentile"),
    (3, (("p4", 4, "4, {q}\\%"), ("p5", 5, "5, {q}\\%")), "$p_e$ at orders four and five", "Order, percentile"),
)


def length(x):
    """A mean interval length: four decimals, scientific notation below 10^-3."""
    if x < 1e-3:
        e = int(np.floor(np.log10(x)))
        return f"\\ensuremath{{{x / 10**e:.2f}\\times10^{{{e}}}}}"
    return f"{x:.4f}"


def coverage():
    records = read(RESULTS / "coverage" / "intervals.csv.gz")
    reps = {len([r for r in records if (int(r["n"]), int(r["gamma"]), r["parameter"]) == (n, g, "alpha")])
            for n, g in CV_CELLS}
    assert len(reps) == 1
    reps = reps.pop()
    # Design of experiments/coverage/run.py: sizes, budget ratios, candidate draws for the targets, the
    # percentiles of their true probabilities, and the nominal level with its normal quantile.
    quantiles = np.linspace(5, 99.9, 10)
    V.update({"CVdesign/small": group(2000), "CVdesign/large": group(5000), "CVdesign/first": "4",
              "CVdesign/second": "16", "CVdesign/reps": str(reps), "CVdesign/candidates": group(1_000_000),
              "CVdesign/lo": f"{quantiles[0]:g}", "CVdesign/hi": f"{quantiles[-1]:g}", "CVdesign/level": "95",
              "CVdesign/z": "1.96"})
    rate, mean_length = {}, {}
    for n, g in CV_CELLS:
        for p in ("alpha", "z1", "z2", "p2", "p3", "p4", "p5"):
            rows = [r for r in records if (int(r["n"]), int(r["gamma"]), r["parameter"]) == (n, g, p)]
            assert sorted(int(r["replication"]) for r in rows) == list(range(1, reps + 1))
            rate[n, g, p] = np.array([column(rows, f"covered{i}").mean() for i in range(1, 11)])
            mean_length[n, g, p] = np.array([column(rows, f"length{i}").mean() for i in range(1, 11)])
    # Summary table: range of coverage over the ten targets and mean length over targets and replications.
    for n, g in CV_CELLS:
        for p, key in (("alpha", "param/0"), ("z1", "param/1"), ("z2", "param/2"),
                       ("p2", "edge/2"), ("p3", "edge/3"), ("p4", "edge/4"), ("p5", "edge/5")):
            k = f"n{n}g{g}/{key}"
            V[k + "lo"], V[k + "hi"] = f"{100 * rate[n, g, p].min():.1f}", f"{100 * rate[n, g, p].max():.1f}"
            V[k + "len"] = length(mean_length[n, g, p].mean())
    for kind, params in (("vertex", ("alpha", "z1", "z2")), ("edge", ("p2", "p3", "p4", "p5"))):
        x = np.concatenate([rate[n, g, p] for n, g in CV_CELLS for p in params])
        V[f"cv-{kind}-low"], V[f"cv-{kind}-high"] = f"{100 * x.min():.1f}", f"{100 * x.max():.1f}"
    V["cv-mean"] = f"{100 * np.mean(list(rate.values())):.1f}"
    params = (("param/0", "$\\alpha_i$"), ("param/1", "$z_{i1}$"), ("param/2", "$z_{i2}$"),
              ("edge/2", "$p_e$, order 2"), ("edge/3", "$p_e$, order 3"), ("edge/4", "$p_e$, order 4"),
              ("edge/5", "$p_e$, order 5"))
    head = (" & \\multicolumn{2}{c}{$\\gamma_m=\\Vsim{CVdesign/first}$} & "
            "\\multicolumn{2}{c}{$\\gamma_m=\\Vsim{CVdesign/second}$}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n")
    lines = []
    for panel, size in enumerate(("small", "large")):
        if panel:
            lines.append("\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\itshape $n=\\Vsim{{CVdesign/{size}}}$}}\\\\")
        n = (2000, 5000)[panel]
        for key, label in params:
            cells = []
            for g in (4, 16):
                k = f"n{n}g{g}/{key}"
                cells += [f"\\Vsim{{{k}lo}}--\\Vsim{{{k}hi}}", f"$\\Vsim{{{k}len}}$"]
            lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
    out = [table(
        "tab:coverage", "Coverage of the one-step intervals.",
        "For each setting, coverage gives the range of empirical coverage of nominal \\Vsim{CVdesign/level}\\% "
        "intervals across ten vertices or possible hyperedges. Mean length averages over all ten and all "
        "\\Vsim{CVdesign/reps} replications.",
        "lrrrr",
        head + "Parameter & Coverage (\\%) & Mean length & Coverage (\\%) & Mean length\\\\", lines)]
    # Detail tables: coverage with its exact binomial standard error and mean length of each target.
    for t, parts, title, first in CV_DETAIL:
        rows = []
        for p, sub, label in parts:
            for i in range(10):
                keys = []
                for s, (n, g) in enumerate(CV_CELLS):
                    k = f"CVfull/{t}/{sub}/{i}/{s}"
                    x = rate[n, g, p][i]
                    V[k + "rate"] = f"{100 * x:.1f}"
                    V[k + "se"] = f"{100 * np.sqrt(x * (1 - x) / (reps - 1)):.1f}"
                    V[k + "length"] = length(mean_length[n, g, p][i])
                    keys.append(k)
                rows.append((label.format(i=i + 1, q=f"{quantiles[i]:.1f}"), keys))
        pads = [aligned([k[s] for _, k in rows for s in pair], suffix="se") for pair in ((0, 2), (1, 3))]
        lines = []
        for panel, (size, settings) in enumerate((("small", (0, 1)), ("large", (2, 3)))):
            if panel:
                lines.append("\\addlinespace[3pt]")
            lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\itshape $n=\\Vsim{{CVdesign/{size}}}$}}\\\\")
            for label, keys in rows:
                cells = []
                for s in settings:
                    k = keys[s]
                    cells += [f"$\\Vsim{{{k}rate}}\\,{pads[s % 2][k]}(\\Vsim{{{k}se}})$", f"$\\Vsim{{{k}length}}$"]
                lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
        out.append(table(
            f"tab:coverage-detail-{t}", f"Coverage and mean interval length for {title}.",
            "Parentheses give Monte Carlo standard errors over \\Vsim{CVdesign/reps} replications.", "lrrrr",
            head + first + " & Coverage (\\%) & Mean length & Coverage (\\%) & Mean length\\\\", lines, size="footnotesize"))
    (OUT / "tables" / "coverage.tex").write_text((out[0] + "\n".join(out[1:])).rstrip() + "\n")


def main():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "values").mkdir(parents=True, exist_ok=True)
    coverage()
    rank_four()
    one_step()
    degree()
    pilots()
    lines = ["% Generated by paper/appendix.py from results/. Do not edit."]
    lines += [f"\\expandafter\\def\\csname VSim@{k}\\endcsname{{{v}}}" for k, v in sorted(V.items())]
    (OUT / "values" / "appendix.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(V)} macros")


if __name__ == "__main__":
    main()
