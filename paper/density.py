"""Figure on the mean degree: errors down to the density of the coauthorship hypergraph, and their macros.

    python paper/density.py [OUTPUT]
"""
import json
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, always, read  # noqa: E402
from simulation import INK, NOTE, RC, STYLE, heading  # noqa: E402

LINES = ("scale", "orderwise", "uniform", "degree")
LOOK = STYLE | {"degree": ("#6B7075", "x", "No positions")}
SHADES = ("#9CCBCB", "#79B6B7", "#5AA0A3", "#3F898E", "#2A7279", "#195B62", "#0B444B")
OWN = (1, 4, 16, 64, 256)
DATA = (("Coauthorship", 2.63), ("Citations", 28.1))   # mean degrees of the two hypergraphs in Section 5


def excess(data):
    """Loss minus the loss of the true probabilities on the same graph."""
    truth = data[data.method == "truth"].set_index(["degree", "graph"]).loss
    return data.assign(excess=data.loss - truth.reindex(pd.MultiIndex.from_frame(data[["degree", "graph"]])).to_numpy())


def by_own_degree(data):
    """Root mean square position error of SCALE by the number of hyperedges of the vertex, pooled over the graphs."""
    rows = [(d.degree, int(low), count, count * e**2) for d in data[data.method == "scale"].itertuples()
            for low, (count, e) in json.loads(d.bins).items()]
    s = pd.DataFrame(rows, columns=["degree", "low", "count", "square"]).groupby(["degree", "low"])[["count", "square"]].sum()
    s = s[s["count"] >= 100]
    return np.sqrt(s.square / s["count"]).unstack("degree")


def axis(ax, letter, title, xlabel, ylabel, xticks, yticks, xlim, ylim):
    ax.set(xscale="log", yscale="log", xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for a, ticks in ((ax.xaxis, xticks), (ax.yaxis, yticks)):
        a.set_major_locator(FixedLocator(ticks))
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(plain)
    heading(ax, letter, title)


def draw(data, output):
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(7.1, 2.55))
    x = sorted(data.degree.unique())
    mean = data.groupby(["method", "degree"])[["position_rmse", "excess"]].mean()
    a, b, c = (fig.add_axes([left, .185, .235, .615]) for left in (.066, .400, .734))
    limits = (1.9, 210)
    axis(a, "A", "Position error", "Mean degree", "Position RMSE", x, (.2, .5, 1, 2), limits, (.16, 2.4))
    axis(b, "B", "Excess loss", "Mean degree", "Percentage points", x, (.1, .3, 1, 3, 10), limits, (.1, 14))
    for ax, name in ((a, "position_rmse"), (b, "excess")):
        for m in LINES:
            color, marker, label = LOOK[m]
            ax.plot(x, mean.loc[m][name], color=color, marker=marker, lw=1.15, markersize=3.9, markeredgewidth=.9, label=label,
                    zorder=4 if m == "scale" else 3)
    for ax, power, name in ((a, -.5, "position_rmse"), (b, -1., "excess")):
        y = mean.loc["scale"][name].iloc[-1] * .8 * (np.array(x[2:]) / x[-1])**power
        ax.plot(x[2:], y, color=NOTE, lw=.8, ls=(0, (4, 2)))
        for label, degree in DATA:
            ax.axvline(degree, lw=.8, color="#B9BEC3", zorder=1)
            ax.annotate(label, (degree, 0), xycoords=("data", "axes fraction"), textcoords="offset points",
                        xytext=(2, 3) if degree < 10 else (-1.5, 3), rotation=90, fontsize=7.4, color=NOTE,
                        ha="left" if degree < 10 else "right", va="bottom")
    axis(c, "C", "SCALE by vertex degree", "Degree of the vertex", "Position RMSE", OWN, (.2, .5, 1, 2), (.85, 300),
         (.1, 2.4))
    own = by_own_degree(data)
    for d, color in zip(own, SHADES):
        line = own[d].loc[lambda s: s.index > 0].dropna()
        c.plot(line.index, line, color=color, marker="o", lw=1.1, markersize=3.1, label=f"{d:g}")
    c.legend(title="Mean degree", title_fontsize=7.6, fontsize=7.4, frameon=False, ncol=2, loc="lower left", handlelength=1.1,
             columnspacing=.8, labelspacing=.18, borderaxespad=.1, handletextpad=.4)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.36, 1.005), ncol=4, frameon=False, fontsize=8.3,
               handlelength=1.7, columnspacing=1.5, handletextpad=.5)
    fig.savefig(output, metadata=dict(CreationDate=None))
    plt.close(fig)


def main(output=ROOT / "paper" / "figures" / "density.pdf"):
    data = excess(read("density/records").assign(fit=lambda d: d.method))
    draw(data, output)
    for d in sorted(data.degree.unique()):
        part = data[data.degree == d]
        for other in ("orderwise", "uniform", "degree"):
            always(part, dict(method="scale"), dict(method=other), ("position_rmse", "loss"))
    loss = data[data.degree == data.degree.min()].groupby("method").loss.mean()
    fits = data[(data.method == "scale") & (data.degree >= 10)].groupby("degree")[["position_rmse", "excess"]].mean()
    slope = {c: np.polyfit(np.log(fits.index), np.log(fits[c]), 1)[0] for c in fits}
    own = by_own_degree(data).loc[lambda d: d.index < 16, lambda d: d.columns >= 10]
    if (own.max(axis=1) / own.min(axis=1)).max() > 1.05:
        raise ValueError("the error of a vertex of low degree changes with the mean degree")
    return ({f"S4/density/{m}/loss": f"{loss[m]:.1f}" for m in ("scale", "orderwise")}
            | {"S4/density/slope/position": f"{slope['position_rmse']:.2f}", "S4/density/slope/loss": f"{slope['excess']:.2f}"})


if __name__ == "__main__":
    print(main(*sys.argv[1:2]))
