"""Figure 3: fitting time by number of vertices (A) and probability error against fitting time (B-E).

    python paper/simulation.py [OUTPUT]
"""
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

from common import ROOT, read  # noqa: E402

INK, NOTE, LIMIT = "#16202B", "#484E55", "#66696C"
SHADE, EDGE = "#F6EDE8", "#E6D3C8"
STYLE = dict(scale=("#19636D", "o", "SCALE"), orderwise=("#C07F12", "v", "Order-by-order"),
             uniform=("#AB3456", "s", "Uniform"), cine=("#6D5192", "^", "CINE"),
             full=("#8A4B20", "D", "Full likelihood"))
RC = {"font.family": "serif", "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42,
      "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#333940", "axes.linewidth": .62,
      "axes.labelsize": 9, "axes.labelcolor": "#18232D", "axes.labelpad": 2.2, "axes.axisbelow": True,
      "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "xtick.major.size": 2.7, "ytick.major.size": 2.7,
      "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.pad": 2.3, "ytick.major.pad": 2.6,
      "grid.color": "#DFE2E5", "grid.linewidth": .43}


def heading(ax, letter, text):
    for x, offset, style in ((letter, 0, dict(fontsize=9.6, fontweight="bold")), (text, 12, dict(fontsize=9.2))):
        ax.annotate(x, (0, 1), xycoords="axes fraction", xytext=(offset, 5), textcoords="offset points", color=INK,
                    **style)


def times(fig, data):
    """Panel A: means and ranges over the graphs of each size."""
    ax = fig.add_axes([.092, .142, .275, .725])
    ax.set(xscale="log", yscale="log", xlim=(23, 141_000), ylim=(.017, 18_400), xlabel="Number of vertices",
           ylabel="Fitting time (s)")
    ax.grid(axis="y")
    ax.minorticks_off()
    ax.axhline(7200, lw=.75, ls=(0, (4, 2)), color=LIMIT)
    ax.annotate("2 h", (.995, 7200), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                ha="right", fontsize=7.9, color=NOTE)
    data = data[data.config.str.startswith("A") & (data.status == "returned")]
    for method in ("full", "cine", "uniform", "orderwise", "scale"):
        d = data[data.method == method].groupby("n").seconds.agg(["mean", "min", "max"])
        color, marker, _ = STYLE[method]
        ax.errorbar(d.index, d["mean"], yerr=(d["mean"] - d["min"], d["max"] - d["mean"]), color=color, marker=marker,
                    lw=1.15, markersize=3.7, markeredgewidth=.8, elinewidth=.8, capsize=1.45, capthick=.8,
                    zorder=4 if method == "scale" else 3)
    ax.xaxis.set_major_locator(FixedLocator([10**k for k in range(2, 6)]))
    ax.yaxis.set_major_locator(FixedLocator([10.**k for k in range(-1, 5)]))
    heading(ax, "A", "Time by number of vertices")


def errors(fig, corner, letter, title, data, name, xlim, ylim, xticks, yticks, places):
    """Mean error against mean time. The shaded region is slower and less accurate than a baseline."""
    ax = fig.add_axes([*corner, .207, .279], xscale="log", yscale="log", xlim=xlim, ylim=ylim,
                      xlabel="Fitting time (s)")
    ax.grid()
    mean = data.groupby("fit")[["seconds", name]].mean()
    x, y = mean.seconds, mean[name]

    def fits(method):
        found = [f for f in mean.index if f[:len(method)] == method and f[len(method):].isdigit()]
        return sorted(found, key=lambda f: int(f[len(method):]))

    uniform, orderwise = fits("uniform"), fits("orderwise")
    full = ["full"] if "full" in mean.index else []
    front, low = [], np.inf
    for u, v in sorted((x[f], y[f]) for f in uniform + orderwise + full):
        if v < low:
            front.append((u, v))
            low = v
    ax.fill_between([*(u for u, _ in front), xlim[1]], [*(v for _, v in front), low], ylim[1], step="post",
                    color=SHADE, zorder=0)
    for group, method in ((uniform, "uniform"), (orderwise, "orderwise")):
        ax.plot(x[group], y[group], color=STYLE[method][0], marker=STYLE[method][1], lw=1.15, markersize=3.2, zorder=3)
    if full:
        ax.plot(x[full], y[full], color=STYLE["full"][0], marker="D", lw=0, markersize=3.8, zorder=4)
    ax.plot(x[["scale"]], y[["scale"]], color=STYLE["scale"][0], marker="o", lw=0, markersize=6, zorder=5,
            markeredgecolor="white", markeredgewidth=.6)
    labels = [(f, f[7:], ((3, 2.2), "left", "bottom")) for f in uniform if f[7:] in ("4", "16", "64", "256")]
    labels += [(f, f[9:], places[f[9:]]) for f in orderwise]
    for fit, text, (offset, ha, va) in labels:
        ax.annotate(text, (x[fit], y[fit]), xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=7,
                    color=NOTE)
    for axis, ticks in ((ax.xaxis, xticks), (ax.yaxis, yticks)):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if letter in "BD":
        ax.set_ylabel("rRMSE")
    heading(ax, letter, title)


def main(output):
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(7.35, 3.7))
    times(fig, read("timing/records"))
    small, joint = read("full_likelihood/records"), read("joint/regular")
    joint = joint[joint.method.isin(("scale", "orderwise", "uniform"))]
    few = dict(xlim=(.07, 1500), xticks=(.1, 1, 10, 100, 1000),
               places={"4": ((-3, -1.5), "right", "top"), "16": ((-3.5, -2.2), "right", "top"),
                       "64": ((3, -1.5), "left", "top")})
    many = dict(xlim=(5.2, 420), xticks=(10, 30, 100, 300),
                places={g: ((0, -3.6), "center", "top") for g in ("4", "16", "64")})
    errors(fig, (.475, .588), "B", "$n=200$, order 2", small, "rrmse_2", ylim=(.178, .375), yticks=(.2, .25, .3), **few)
    errors(fig, (.778, .588), "C", "$n=200$, order 4", small, "rrmse_4", ylim=(.29, 1.55), yticks=(.4, .6, 1), **few)
    errors(fig, (.475, .142), "D", "$n=10^4$, pooled", joint, "rrmse", ylim=(.104, .66), yticks=(.15, .25, .4), **many)
    errors(fig, (.778, .142), "E", "$n=10^4$, order 9", joint, "rrmse_9", ylim=(.21, 17), yticks=(.3, 1, 3, 10), **many)
    handles = [Line2D([], [], color=color, marker=marker, lw=1.25, markersize=4.4, label=label)
               for color, marker, label in STYLE.values()]
    handles.append(Patch(facecolor=SHADE, edgecolor=EDGE, lw=1, label="Dominated by baselines"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.525, 1.005), ncol=6, frameon=False, fontsize=8.6,
               labelcolor=INK, handlelength=1.5, handletextpad=.45, columnspacing=1.3)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "paper" / "figures" / "simulation.pdf")
