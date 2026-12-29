"""Panel C of Figure 1: pooled relative probability error against fitting time at n = 200.

Means over the 100 graphs of the full-likelihood comparison (orders two to four, ridge 1), read from
results/full_likelihood/records.csv.gz: the pooled rRMSE and the reported fitting time (column seconds).
The shading covers every time and error at least as large as those of one measured baseline (uniform sampling at
some budget or the full likelihood).

Usage: python frontier.py RECORDS.csv.gz OUT.pdf
"""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "mathtext.fontset": "cm", "axes.linewidth": .5,
                     "xtick.major.width": .5, "ytick.major.width": .5, "xtick.minor.width": .4,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False})
TEAL, RUST, GREY = "#19636D", "#AB3456", "#8A4B20"
src, out = Path(sys.argv[1]), sys.argv[2]


def read(key):
    values = defaultdict(dict)
    with gzip.open(src, "rt") as handle:
        for row in csv.DictReader(handle):
            name = row["method"] if row["method"] == "full" else f"{row['method']}{row['budget']}"
            values[name][int(row["graph"])] = float(row[key])
    for method, by_graph in values.items():
        assert sorted(by_graph) == list(range(1, 101)), method
    return {m: float(np.mean(list(v.values()))) for m, v in values.items()}


err, sec = read("rrmse"), read("seconds")
S, U = ("scale4", "scale16", "scale64"), ("uniform4", "uniform16", "uniform64", "uniform256")
xs, ys = [sec[m] for m in S], [err[m] for m in S]
xu, yu = [sec[m] for m in U], [err[m] for m in U]
xf, yf = sec["full"], err["full"]
# The text states that every uniform budget but the smallest is slower and less accurate than some SCALE budget.
for t, e in zip(xu[1:], yu[1:]):
    assert any(a <= t and b <= e for a, b in zip(xs, ys))

fig = plt.figure(figsize=(4.45 / 2.54, 3.75 / 2.54))
ax = fig.add_axes([.2, .19, .77, .76])
ax.set_facecolor("none")
ax.set(xscale="log", yscale="log", xlim=(.2, 5000), ylim=(.198, .45))
x1, y1 = ax.get_xlim()[1], ax.get_ylim()[1]
ax.fill_between([*xu, xf, x1], [*yu, yf, yf], y1, step="post", color=RUST, alpha=.12, lw=0, zorder=0)
ax.plot([xu[-1], xf], [yu[-1], yf], color=RUST, lw=.9, ls=":", zorder=1)
ax.plot(xu, yu, color=RUST, lw=1, marker="s", ms=2.4, zorder=3)
ax.plot(xs, ys, color=TEAL, lw=1.3, marker="o", ms=3, zorder=4)
ax.plot([xf], [yf], color=GREY, marker="D", ms=3, lw=0, zorder=4)
ax.annotate("full\nlikelihood", (xf, yf), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
            fontsize=5.8, color=GREY, linespacing=.9)
for g, x, y in zip((4, 16, 64), xs, ys):
    ax.annotate(f"{g}", (x, y), xytext=(0, -3.5), textcoords="offset points", ha="center", va="top", fontsize=5.3,
                color=TEAL)
for g, x, y in zip((4, 16, 64, 256), xu, yu):
    ax.annotate(f"{g}", (x, y), xytext=(3, 1.5), textcoords="offset points", ha="left", va="bottom", fontsize=5.3,
                color=RUST)
ax.text(12, .37, "uniform", fontsize=6.5, color=RUST, fontweight="bold", ha="left", va="center")
ax.text(12, .318, "more draws,\nsame frontier", fontsize=5.8, color=RUST, ha="left", va="center", linespacing=.95)
ax.text(10, .207, "SCALE", fontsize=6.5, color=TEAL, fontweight="bold", ha="left", va="center")
# Vertical arrow between uniform and SCALE at gamma = 16: similar time, lower error. It touches neither curve.
ax.annotate("", xy=(1.15, .2385), xytext=(1.15, .2725),
            arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.4", color=TEAL, lw=1, shrinkA=0, shrinkB=0))
plain = FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_locator(LogLocator(subs=(1.0,)))
ax.yaxis.set_major_locator(FixedLocator([.2, .3, .4]))
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(plain)
    axis.set_minor_formatter(NullFormatter())
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.set_xlabel("fitting time (s)", fontsize=6.5, labelpad=1.2)
ax.set_ylabel(r"relative error of $\hat p_e$", fontsize=6.5, labelpad=1.2)
ax.tick_params(length=2, pad=1.5)
ax.tick_params(which="minor", length=1.2)
fig.savefig(out, transparent=True, metadata={"CreationDate": None})
