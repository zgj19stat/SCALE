"""Figure 3: fitting time by network size, and probability error against fitting time.

    python paper/simulation.py

Reads results/timing/ (panel A), results/full_likelihood/ (panels B and C) and results/joint/ (panels D and E)
through paper/timing.py and paper/joint.py, and writes paper/figures/simulation.pdf.
"""
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "scale-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

import joint
import timing

OUT = Path(__file__).resolve().parent / "figures" / "simulation.pdf"
WIDTH, HEIGHT = 7.35, 3.91
INK, LABEL, SPINE, GRID, LIMIT = "#16202B", "#18232D", "#333940", "#DFE2E5", "#66696C"
SHADE, SHADE_EDGE = "#F6EDE8", "#E6D3C8"
COLORS, MARKERS = timing.COLORS, timing.MARKERS
NAMES = dict(scale="SCALE", uniform="Uniform", cine="CINE", full="Full likelihood")
STYLE = {"font.family": "serif", "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42, "axes.spines.right": False,
         "axes.spines.top": False, "axes.edgecolor": SPINE, "axes.linewidth": .62, "axes.labelsize": 9,
         "axes.labelcolor": LABEL, "axes.labelpad": 2.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
         "xtick.major.size": 2.7, "ytick.major.size": 2.7, "xtick.major.width": .6, "ytick.major.width": .6,
         "xtick.major.pad": 2.3, "ytick.major.pad": 2.6, "axes.axisbelow": True, "grid.alpha": 1, "grid.color": GRID, "grid.linewidth": .43}


def title(ax, letter, text):
    for shift, string, options in ((0, letter, dict(fontsize=9.6, fontweight="bold")), (12, text, dict(fontsize=9.2))):
        ax.annotate(string, (0, 1), xycoords="axes fraction", xytext=(shift, 5), textcoords="offset points",
                    color=INK, **options)


def time_by_size(ax):
    """Means and ranges over the five graphs of the second batch, with the fitted line of SCALE for n >= 512."""
    fits = timing.load()
    ax.set(xscale="log", yscale="log", xlim=(23, 141_000), ylim=(.017, 18_400),
           xlabel="Number of vertices", ylabel="Fitting time (s)")
    ax.xaxis.labelpad, ax.yaxis.labelpad = 3.2, 3.7
    ax.grid(axis="y")
    ax.axhline(timing.TIME_LIMIT, lw=.75, ls=(0, (4, 2)), color=LIMIT)
    ax.annotate("2 h", (.995, timing.TIME_LIMIT), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha="right", fontsize=7.9, color="#484E55")
    for method in timing.METHODS:
        groups = {n: fits["second", f"A{n}", method] for n in timing.PANELS["A"]}
        times = {n: timing.seconds(g) for n, g in groups.items() if timing.seconds(g) is not None}
        x = list(times)
        y, low, high = (np.array([f(t) for t in times.values()]) for f in (np.mean, np.min, np.max))
        ax.errorbar(x, y, yerr=(y - low, high - y), color=COLORS[method], marker=MARKERS[method], lw=1.15,
                    markersize=3.7, markeredgewidth=.8, elinewidth=.8, capsize=1.45, capthick=.8, zorder=3)
        stopped = [n for n, g in groups.items() if any(r["status"] == "time_limit" for r in g)]
        ax.plot(stopped, [timing.TIME_LIMIT] * len(stopped), ls="none", marker="x", markersize=6, markeredgewidth=1.5,
                color=COLORS[method], zorder=3)
    line = np.geomspace(512, 100_000, 100)
    ax.plot(line, np.exp(np.polyval(timing.slope(fits), np.log(line))), ls=":", lw=1.12, color=COLORS["scale"], zorder=3)
    ax.xaxis.set_major_locator(FixedLocator([10**k for k in range(2, 6)]))
    ax.yaxis.set_major_locator(FixedLocator([10.**k for k in range(-1, 5)]))


def error_against_time(ax, stats, key, uniform, shown, full=False, centered=()):
    """Means of time and error with 95% Monte Carlo intervals. The shading covers every time and error at least as
    large as those of uniform sampling at some budget or of the full likelihood."""
    def points(names):
        time, error = (np.array([stats[name, k] for name in names]) for k in ("seconds", key))
        return time[:, 0], error[:, 0], 1.96 * time[:, 1], 1.96 * error[:, 1]

    budgets = dict(scale=joint.CP_SCALE, uniform=uniform)
    series = {m: points([f"{m}{g}" for g in grid]) for m, grid in budgets.items()}
    if full:
        series["full"] = points(["full"])
    baselines = [(t, e) for m in ("uniform", "full") if m in series for t, e in zip(*series[m][:2])]
    assert all(b[0] > a[0] and b[1] < a[1] for a, b in zip(baselines, baselines[1:]))
    # The text states that some SCALE budget is faster and more accurate than each larger uniform budget.
    for t, e in zip(*(v[1:] for v in series["uniform"][:2])):
        assert any(ts < t and es < e for ts, es in zip(*series["scale"][:2])), key
    x, y = zip(*baselines)
    right, top = ax.get_xlim()[1], ax.get_ylim()[1]
    ax.fill_between([*x, right], [*y, y[-1]], top, step="post", color=SHADE, zorder=0)
    ax.grid()
    if full:
        ax.plot(x[-2:], y[-2:], ls=":", lw=1, color=COLORS["uniform"], zorder=2)
    for method in ("full", "uniform", "scale"):
        if method not in series:
            continue
        t, e, te, ee = series[method]
        ax.errorbar(t, e, xerr=te, yerr=ee, color=COLORS[method], marker=MARKERS[method], lw=1.15, markersize=3.2,
                    markeredgewidth=.8, elinewidth=.8, capsize=1.45, capthick=.8, zorder=3)
        for g, a, b in zip(budgets.get(method, ()), t, e):
            above, middle = method == "uniform", method == "scale" or g in centered
            if g in shown:
                ax.annotate(f"{g}", (a, b), xytext=(0 if middle else 3, 2.75 if above else -3), textcoords="offset points",
                            ha="center" if middle else "left", va="bottom" if above else "top", fontsize=7.15,
                            color=COLORS[method])


def ticks(ax, x, y):
    for axis, marks in ((ax.xaxis, x), (ax.yaxis, y)):
        axis.set_major_locator(FixedLocator(marks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def main():
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes([.092, .133, .275, .714])
    time_by_size(ax)
    ax.minorticks_off()
    title(ax, "A", "Time by network size")

    small, large = joint.full_likelihood_stats(), joint.cost_precision()
    few, many = dict(xlim=(.182, 2300)), dict(xlim=(31, 2450))
    panels = (
        ("B", "$n=200$, order 2", (.475, .574), small, 2, few, (.185, .39), (1, 10, 100, 1000), (.2, .25, .3)),
        ("C", "$n=200$, order 4", (.778, .574), small, 4, few, (.271, 1.71), (1, 10, 100, 1000), (.3, .5, .8, 1.2)),
        ("D", "$n=10^4$, pooled", (.475, .133), large, "rrmse", many, (.106, .7), (50, 100, 250, 500, 1500), (.15, .25, .4, .6)),
        ("E", "$n=10^4$, order 9", (.778, .133), large, "rrmse_9", many, (.174, 23), (50, 100, 250, 500, 1500), (.3, 1, 3, 10)),
    )
    for letter, text, corner, stats, key, xlim, ylim, x, y in panels:
        ax = fig.add_axes([*corner, .207, .273], xscale="log", yscale="log", ylim=ylim, xlabel="Fitting time (s)", **xlim)
        if stats is small:
            error_against_time(ax, stats, key, (4, 16, 64, 256), (4, 16, 64, 256), full=True)
        else:
            error_against_time(ax, stats, key, joint.CP_UNIFORM, (4, 16, 64, 256), centered=(256,))
        ticks(ax, x, y)
        if letter in "BD":
            ax.set_ylabel("rRMSE")
        title(ax, letter, text)

    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=1.25, markersize=4, label=NAMES[m]) for m in NAMES]
    handles.append(Patch(facecolor=SHADE, edgecolor=SHADE_EDGE, lw=1, label="Dominated by baselines"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.525, 1.0037), ncol=5, frameon=False, fontsize=9.25,
               labelcolor=INK, handlelength=1.6, handletextpad=.5, columnspacing=1.7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"CreationDate": None})
    plt.close(fig)
    print("figures/simulation.pdf")


if __name__ == "__main__":
    main()
