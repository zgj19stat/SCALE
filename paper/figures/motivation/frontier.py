"""Panel C of Figure 1: pooled relative probability error against fitting time at n = 200 (orders two to four, ridge 1).

Means over graphs 1-100 for SCALE and uniform sampling, read from results/full_likelihood/records.csv.gz. The time of the
full likelihood is the mean over graphs 1-10, which were timed. The shading covers every time and error at least as large as
those of uniform sampling at some budget or of the full likelihood.

Usage: python frontier.py RECORDS.csv.gz OUT.pdf
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "mathtext.fontset": "cm", "axes.linewidth": .5,
                     "xtick.major.width": .5, "ytick.major.width": .5, "xtick.minor.width": .4,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False})
TEAL, RUST, BROWN = "#19636D", "#AB3456", "#8A4B20"
data = pd.read_csv(sys.argv[1])
budgets = (4, 16, 64, 256)
uniform = [data[(data.method == "uniform") & (data.gamma == b)] for b in budgets]
scale, full = (data[data.method == m] for m in ("scale", "full"))
assert all(x.graph.nunique() == 100 for x in (*uniform, scale, full)) and full.seconds.count() == 10
xu, yu = [x.seconds.mean() for x in uniform], [x.rrmse.mean() for x in uniform]
xs, ys, xf, yf = scale.seconds.mean(), scale.rrmse.mean(), full.seconds.mean(), full.rrmse.mean()
# The text: SCALE and the full likelihood have the same mean error, and uniform sampling reaches it at no budget.
assert all(ys < y for y in yu) and abs(ys - yf) < 1e-3

fig = plt.figure(figsize=(4.45 / 2.54, 3.75 / 2.54))
ax = fig.add_axes([.2, .19, .77, .76])
ax.set_facecolor("none")
ax.set(xscale="log", yscale="log", xlim=(.008, 2000), ylim=(.186, .45))
x1, y1 = ax.get_xlim()[1], ax.get_ylim()[1]
ax.fill_between([*xu, xf, x1], [*yu, yf, yf], y1, step="post", color=RUST, alpha=.12, lw=0, zorder=0)
ax.plot(xu, yu, color=RUST, lw=1, marker="s", ms=2.4, zorder=3)
ax.plot([xf], [yf], color=BROWN, marker="D", ms=3, lw=0, zorder=4)
ax.plot([xs], [ys], color=TEAL, marker="o", ms=4.6, lw=0, zorder=5)
ax.annotate("Full\nLikelihood", (xf, yf), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
            fontsize=5.8, color=BROWN, linespacing=.9)
for b, x, y in zip(budgets, xu, yu):
    ax.annotate(f"{b}", (x, y), xytext=(3, 1.5), textcoords="offset points", ha="left", va="bottom", fontsize=5.3, color=RUST)
ax.text(.8, .375, "Uniform Sampling", fontsize=6, color=RUST, fontweight="bold", ha="left", va="center")
ax.text(.8, .328, "More Draws,\nSame Frontier", fontsize=5.8, color=RUST, ha="left", va="center", linespacing=.95)
ax.annotate("SCALE", (xs, ys), xytext=(-4, -.2), textcoords="offset points", ha="right", va="center", fontsize=6.5, color=TEAL,
            fontweight="bold")
ax.annotate("", xy=(xs * 1.5, ys), xytext=(xf / 1.45, ys),
            arrowprops=dict(arrowstyle="-|>,head_width=.2,head_length=.4", color=TEAL, lw=.9, shrinkA=0, shrinkB=0), zorder=2)
speed = round(xf / xs, -1)
ax.text(np.sqrt(xs * xf), .2085, f"Same Error, {speed:,.0f}× Faster", fontsize=5.8, color=TEAL, ha="center", va="top")
print(f"full likelihood {xf:.1f} s, SCALE {xs:.3f} s, ratio {xf / xs:.0f}")
plain = FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_locator(FixedLocator([.01, .1, 1, 10, 100, 1000]))
ax.xaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
ax.yaxis.set_major_locator(FixedLocator([.2, .3, .4]))
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(plain)
    axis.set_minor_formatter(NullFormatter())
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.set_xlabel("Fitting Time (s)", fontsize=6.5, labelpad=1.2)
ax.set_ylabel(r"Relative Error of $\hat p_e$", fontsize=6.5, labelpad=1.2)
ax.tick_params(length=2, pad=1.5)
ax.tick_params(which="minor", length=1.2)
fig.savefig(sys.argv[2], transparent=True, metadata={"CreationDate": None})
