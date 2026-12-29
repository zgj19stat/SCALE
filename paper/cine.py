"""Paired comparison of SCALE and CINE: macros C/* and eval-count, table tables/cine.tex.

    python paper/cine.py

Reads results/cine/records.csv.gz and writes paper/values/cine.tex and paper/tables/cine.tex.
"""
import csv
import gzip
import re
from pathlib import Path

import numpy as np
from latex import table

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "results" / "cine" / "records.csv.gz"
SIZES = (32, 64, 128, 256, 512, 1024)
BOOTSTRAP_SEED = 20261211
BOOTSTRAP_DRAWS = 10_000
# Every per-graph outcome, in the order in which the paired bootstrap consumed the random stream.
OUTCOMES = ("alpha_rmse", "build_seconds", "position_rmse", "retained", "rrmse", "rrmse_2", "rrmse_3",
            "rrmse_4", "rrmse_5", "seconds", "suffix_multiplications")


def load():
    with gzip.open(RECORDS, "rt") as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    for n in SIZES:
        for method in ("scale", "cine"):
            selected = sorted((r for r in rows if int(r["n"]) == n and r["method"] == method),
                              key=lambda r: int(r["graph"]))
            assert [int(r["graph"]) for r in selected] == list(range(1, 101)), (n, method)
            data[n, method] = {key: np.array([float(r[key]) for r in selected]) for key in OUTCOMES}
            data[n, method]["converged"] = np.array([r["converged"] == "1" for r in selected])
            data[n, method]["evaluation_draws"] = {int(r["evaluation_draws"]) for r in selected}
    return data


def paired(values, references, rng):
    """Ratio of means with a paired percentile bootstrap interval over graphs."""
    if references.mean() <= 0.:
        return None
    draw = rng.integers(len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    ratios = values[draw].mean(axis=1) / references[draw].mean(axis=1)
    return values.mean() / references.mean(), np.quantile(ratios, (.025, .975))


def sci(x, digits=2):
    e = int(np.floor(np.log10(abs(x))))
    return f"{x / 10**e:.{digits}f}\\times10^{{{e}}}"


def err(x):
    return sci(x) if abs(x) >= 1000 else f"{x:.3f}"


def err_se(x):
    y = 1000 * x
    return sci(y, 1) if abs(y) >= 1000 else f"{y:.1f}"


def sec(x):
    return f"{x:.2f}"


def ratio(x):
    return sci(x, 1) if (abs(x) >= 1000 or abs(x) < .01) else f"{x:.2f}"


def best_flags(values, fmt):
    shown = [float(fmt(v).replace("\\times10^{", "e").replace("}", "")) for v in values]
    return [s == min(shown) for s in shown]


def se_pads(texts):
    """Phantom zeros that align the standard errors of one column on the decimal point."""
    widths = [len(m[1]) if (m := re.fullmatch(r"-?(\d+)(?:\.\d+)?", t)) else None for t in texts]
    top = max([w for w in widths if w is not None], default=0)
    return ["" if w is None or w == top else f"\\phantom{{{'0' * (top - w)}}}" for w in widths]


def main():
    data = load()
    values = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = {}
    for n in SIZES:
        for key in OUTCOMES:
            intervals[n, key] = paired(data[n, "scale"][key], data[n, "cine"][key], rng)
    outcomes = (("seconds", "Time (s)", sec, sec), ("rrmse", "Pooled rRMSE", err, err_se),
                ("position_rmse", "Position RMSE", err, err_se))
    rows = []
    for n in SIZES:
        for j, (key, label, fmt, fmt_se) in enumerate(outcomes):
            means = []
            for method in ("scale", "cine"):
                x = data[n, method][key]
                values[f"C/n{n}/{method}/{key}"] = fmt(x.mean())
                values[f"C/n{n}/{method}/{key}SE"] = fmt_se(x.std(ddof=1) / np.sqrt(len(x)))
                means.append(x.mean())
            point, (low, high) = intervals[n, key]
            values[f"C/n{n}/{key}"] = ratio(point)
            values[f"C/n{n}/{key}lo"], values[f"C/n{n}/{key}hi"] = ratio(low), ratio(high)
            rows.append((n, key, label, best_flags(means, fmt), f"{n:,}".replace(",", "{,}") if j == 0 else ""))
    values["C/cine-capped"] = str(int((~data[1024, "cine"]["converged"]).sum()))
    draws, = set.union(*(data[n, m]["evaluation_draws"] for n in SIZES for m in ("scale", "cine")))
    values["eval-count"] = f"{draws:,}".replace(",", "{,}")

    pads = {}
    for method in ("scale", "cine"):
        keys = [f"C/n{n}/{method}/{key}" for n, key, *_ in rows]
        pads.update(zip(keys, se_pads([values[k + "SE"] for k in keys])))
    lines = []
    for n, key, label, flags, first in rows:
        if first and n != SIZES[0]:
            lines.append("\\addlinespace[2pt]")
        cells = []
        for method, bold in zip(("scale", "cine"), flags):
            k = f"C/n{n}/{method}/{key}"
            mean = f"\\mathbf{{\\Vsim{{{k}}}}}" if bold else f"\\Vsim{{{k}}}"
            cells.append(f"${mean}\\,{pads[k]}(\\Vsim{{{k}SE}})$")
        lines.append(f"{first} & {label} & " + " & ".join(cells) +
                     f" & $\\Vsim{{C/n{n}/{key}}}$ & $[\\Vsim{{C/n{n}/{key}lo}},\\ \\Vsim{{C/n{n}/{key}hi}}]$\\\\")
    (ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "values").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "tables" / "cine.tex").write_text(table(
        "tab:cine", "Comparison with CINE.",
        "We use 100 paired graphs at each size. Each ratio divides the SCALE mean by the CINE mean. The 95\\% "
        "intervals use a paired bootstrap. Parentheses give Monte Carlo standard errors ($10^{-3}$ units for "
        "errors, seconds for time). Bold marks the smaller displayed mean or both means if tied.",
        "rlrrrr", "$n$ & Outcome & SCALE & CINE & Ratio & 95\\% interval\\\\", lines))
    (ROOT / "paper" / "values" / "cine.tex").write_text(
        "% Generated by paper/cine.py from results/cine. Do not edit.\n" +
        "".join(f"\\expandafter\\def\\csname VSim@{k}\\endcsname{{{v}}}\n" for k, v in sorted(values.items())))
    print(f"{len(values)} macros, tables/cine.tex")


if __name__ == "__main__":
    main()
