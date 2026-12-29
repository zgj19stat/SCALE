"""Timing study: macros T/* and time-slope, table tables/timing.tex, figure timing-order.pdf.

    python paper/timing.py

Reads results/timing/records.csv.gz and writes paper/values/timing.tex, paper/tables/timing.tex
and paper/figures/timing-order.pdf (panel B, n = 500 against the highest order M). paper/simulation.py draws panel A
(orders two to five against n). The figures show the second batch.
"""
import csv
import gzip
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "scale-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from latex import table

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "results" / "timing" / "records.csv.gz"
PANELS = {"A": (32, 64, 128, 256, 512, 1024, 2048, 4096, 10000, 30000, 100000), "B": tuple(range(3, 10))}
METHODS = ("scale", "uniform", "cine", "full")
BATCH_KEYS = {"first": "pilot", "second": "full"}  # macro prefixes used in the manuscript
TIME_LIMIT = 7200.  # seconds; the wall-time limit of experiments/timing/run.py

plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.axisbelow": True, "grid.alpha": .2})
COLORS = dict(scale="#19636D", uniform="#AB3456", cine="#6D5192", full="#8A4B20")
LABELS = dict(scale="SCALE", uniform="Uniform", cine="CINE", full="Full likelihood")
MARKERS = dict(scale="o", uniform="s", cine="^", full="D")


def load():
    with gzip.open(RECORDS, "rt") as stream:
        rows = list(csv.DictReader(stream))
    fits = {}
    for r in rows:
        fits.setdefault((r["batch"], r["config"], r["method"]), []).append(r)
    for key, group in fits.items():
        assert len(group) == 5, key
    return fits


def counts(group):
    """Returned, converged, iteration-limited, timed out, memory limit, not started."""
    c = np.zeros(6, dtype=int)
    for r in group:
        if r["status"] == "returned":
            c[0] += 1
            c[1] += r["converged"] == "1"
            c[2] += r["converged"] != "1" and r["iteration_limit"] == "1"
        else:
            c[{"time_limit": 3, "memory_limit": 4, "not_started": 5}[r["status"]]] += 1
    return c


def seconds(group):
    """Times of five returned fits, or None if any fit did not return."""
    if any(r["status"] != "returned" for r in group):
        return None
    return np.array([float(r["seconds"]) for r in group])


def slope(fits, per_iteration=False):
    sizes = [n for n in PANELS["A"] if n >= 512]
    means = [seconds(fits["second", f"A{n}", "scale"]).mean() for n in sizes]
    if per_iteration:
        means = [t / np.mean([float(r["iterations"]) for r in fits["second", f"A{n}", "scale"]])
                 for t, n in zip(means, sizes)]
    return np.polyfit(np.log(sizes), np.log(means), 1)


def finished(fits, values):
    lines = []
    for panel, title in (("A", "Panel A: orders two through five, varying $n$"), ("B", "Panel B: $n=500$, varying $M$")):
        if panel == "B":
            lines.append("\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\itshape {title}}}\\\\")
        for c in PANELS[panel]:
            cells = []
            for batch in ("first", "second"):
                for m in METHODS:
                    n = counts(fits[batch, f"{panel}{c}", m])
                    assert n[0] == n[1] + n[2] and n[0] + n[3] + n[4] + n[5] == 5 and n[5] in (0, 5)
                    key = f"T/{BATCH_KEYS[batch]}/{panel}{c}/{m}/0"
                    values[key] = str(n[0])
                    cells.append("\\multicolumn{1}{c}{---}" if n[5] else f"\\Vsim{{{key}}}")
            lines.append(f"{c:,}".replace(",", "{,}") + " & " + " & ".join(cells) + "\\\\")
    names = " & ".join(["SCALE & Uniform & CINE & Full"] * 2)
    head = (" & \\multicolumn{4}{c}{First batch} & \\multicolumn{4}{c}{Second batch}\\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n"
            f"$n$ or $M$ & {names}\\\\")
    return table("tab:timing", "Fits that finished within the limits, out of five graphs per configuration.",
                 "Full denotes the full likelihood and Uniform uses offsets. A dash marks a configuration "
                 "skipped because the method reached the time or memory limit in either batch at a smaller one "
                 "in the same panel.",
                 "rcccccccc", head, lines)


def figure(fits, path):
    """Fitting time at n = 500 against the highest order M in the second batch."""
    fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
    for method in METHODS:
        x, y, bounds, censored = [], [], [], []
        for c in PANELS["B"]:
            group = fits["second", f"B{c}", method]
            t = seconds(group)
            x.append(c)
            y.append(t.mean() if t is not None else np.nan)
            bounds.append([t.min(), t.max()] if t is not None else [np.nan, np.nan])
            if any(r["status"] == "time_limit" for r in group):
                censored.append(c)
        # Missing positions stay in the series so that lines do not bridge them.
        lower, upper = np.asarray(bounds).T
        ax.errorbar(x, y, yerr=[np.array(y) - lower, upper - np.array(y)], marker=MARKERS[method], lw=1.3,
                    markersize=4, capsize=2, color=COLORS[method], label=LABELS[method])
        ax.plot(censored, [TIME_LIMIT] * len(censored), ls="none", marker="x", markersize=7,
                color=COLORS[method], markeredgewidth=1.5)
    ax.axhline(TIME_LIMIT, lw=.7, ls="--", color=".45")
    ax.set_xticks(range(3, 10))
    ax.set_yscale("log")
    ax.set(xlabel="Highest order", ylabel="Fitting time (s)")
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    fits = load()
    values = {}
    values["time-slope"] = f"{slope(fits)[0]:.2f}"
    values["time-slope-iteration"] = f"{slope(fits, per_iteration=True)[0]:.2f}"
    for folder in ("values", "tables", "figures"):
        (ROOT / "paper" / folder).mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "tables" / "timing.tex").write_text(finished(fits, values))
    figure(fits, ROOT / "paper" / "figures" / "timing-order.pdf")
    (ROOT / "paper" / "values" / "timing.tex").write_text(
        "% Generated by paper/timing.py from results/timing. Do not edit.\n" +
        "".join(f"\\expandafter\\def\\csname VSim@{k}\\endcsname{{{v}}}\n" for k, v in sorted(values.items())))
    print(f"{len(values)} macros, tables/timing.tex, figures/timing-order.pdf")


if __name__ == "__main__":
    main()
