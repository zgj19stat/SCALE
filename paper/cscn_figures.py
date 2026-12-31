"""Figures 4 and 5 of the article.

    python paper/cscn_figures.py [coauthorship] [citations]

Reads results/cscn (or the folder named by CSCN_RESULTS). Point and line clouds are rasterized, all text is
vector.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import use

use("Agg")
import matplotlib as mpl
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("CSCN_RESULTS", ROOT / "results" / "cscn"))
FIGURES = Path(os.environ.get("CSCN_FIGURES", ROOT / "paper" / "figures"))
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "lines.solid_capstyle": "round",
}
ink = "#132D40"
mute = "#476173"
light = "#BCCBD4"
hair = "#D5DFE4"
chalk = "#F4F7F8"
# A color key is local to a network, shared across both citation roles.
zc = [
    "#93A3AC",
    "#1966A5",
    "#DB582D",
    "#00887E",
    "#9A4C94",
    "#B28314",
    "#517B37",
    "#6752B7",
    "#A76241",
    "#CA3F6C",
    "#147F9C",
    "#457358",
    "#A23954",
    "#33407F",
]
dc = [
    "#93A3AC",
    "#235A9D",
    "#A94468",
    "#BA7800",
    "#008478",
    "#697F35",
    "#7353AF",
    "#1986AC",
    "#D55328",
    "#8B5A3C",
    "#407F8B",
    "#91613D",
    "#696A9C",
]


def mix(c, x=0.22):
    return tuple(x + (1 - x) * np.array(to_rgb(c)))


def dark(c):
    return tuple(np.array(to_rgb(c)) * 0.84)


def new(H):
    fig = plt.figure(figsize=(10, H / 100), dpi=125)
    a = fig.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 1000), ylim=(H, 0))
    a.set_axis_off()
    return fig, a


def tx(a, x, y, s, size=12, c=ink, b=False, h="left", fam=None, **kw):
    if fam:
        kw["fontfamily"] = fam
    return a.text(
        x,
        y,
        str(s),
        size=size,
        color=c,
        weight="bold" if b else "normal",
        ha=h,
        va="center",
        **kw,
    )


def rule(a, x, y, X, Y, c=hair, lw=1, **kw):
    a.plot([x, X], [y, Y], lw=lw, color=c, **kw)


def rect(a, x, y, w, h, c, **kw):
    a.add_patch(Rectangle((x, y), w, h, fc=c, ec="none", **kw))


def save(fig, name):
    fig.savefig(FIGURES / (name + ".pdf"), dpi=420, metadata={"Creator": None, "CreationDate": None})
    plt.close(fig)


def head(a, i, y, title, note):
    tx(a, 8, y, i, 16, ink, True)
    rule(a, 37, y - 10, 37, y + 10, light, 1.3)
    tx(a, 52, y, title, 17, ink, True)
    tx(a, 992, y, note, 12, mute, False, "right")


METHOD = dict(
    scale=("SCALE", "#19636D", "o"),
    orderwise=("Order-by-order", "#C07F12", "v"),
    uniform=("Uniform", "#AB3456", "s"),
)


def axes(fig, H, x, y, w, h):
    """Axes at drawing coordinates (x, y) of the upper left corner."""
    ax = fig.add_axes([x / 1000, 1 - (y + h) / H, w / 1000, h / H])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(mute)
    ax.tick_params(labelsize=11, color=mute, labelcolor=ink, length=4)
    ax.grid(axis="y", color="#E6ECEF", lw=0.8)
    ax.set_axisbelow(True)
    return ax


def wrap(label, width=26):
    """A long label on two lines."""
    return label.replace(" & ", " &\n") if len(label) > width else label


def names(hubs, role, group):
    """The two hubs. The identifier suffix is dropped unless two hubs of the role share a name."""
    here = hubs[hubs.role == role]
    short = here.name.str.split(" [", regex=False).str[0]
    rows = here[here.group == group].sort_values("rank")
    return [r["name"] if (short == short[j]).sum() > 1 else short[j] for j, r in rows.iterrows()]


def tradeoff(ax):
    """Mean fitting time and relative loss over the splits, for increasing numbers of draws."""
    d = pd.read_csv(RESULTS / "coauthor-loss.csv")
    d = d[d.method.isin(METHOD)].fillna({"gamma": 0}).groupby(["method", "gamma"])[["loss", "constant"]].sum()
    t = pd.read_csv(RESULTS / "timing.csv")
    t = t[(t.network == "C") & (t.data != "full")]
    t.loc[t.method == "scale", "gamma"] = 0
    d["seconds"] = t.groupby(["method", "gamma"]).seconds.mean()
    d["value"] = 100 * d.loss / d.constant
    d = d.reset_index()
    ax.axhline(100, color=mute, lw=1, ls=(0, (4, 3)), zorder=1)
    for k in ("uniform", "orderwise", "scale"):
        q = d[d.method == k].sort_values("gamma")
        label, color, marker = METHOD[k]
        ax.plot(
            q.seconds,
            q.value,
            color=color,
            marker=marker,
            ms=8 if k != "scale" else 10,
            lw=1.7,
            mec="white",
            mew=1,
            zorder=4,
        )
        for r in q.itertuples():
            if k != "scale":
                ax.annotate(
                    f"{r.gamma:g}",
                    (r.seconds, r.value),
                    xytext=((-9, 0) if r.value < 99 else (0, 11)) if k == "uniform" else (0, -15),
                    textcoords="offset points",
                    ha="right" if k == "uniform" and r.value < 99 else "center",
                    va="center",
                    fontsize=10.5,
                    color=mute,
                )
        at = q.iloc[0 if k == "uniform" else -1]
        ax.annotate(
            label,
            (at.seconds, at.value),
            xytext=dict(uniform=(9, 0), orderwise=(-2, 12), scale=(-11, 0))[k],
            textcoords="offset points",
            ha=dict(uniform="left", orderwise="left", scale="right")[k],
            va="center",
            fontsize=11.5,
            color=dark(color),
            weight="bold",
        )
    lo, hi = d.seconds.min(), d.seconds.max()
    ax.set_xscale("log")
    ax.set_xlim(lo / 1.6, hi * 1.6)
    ticks = [t for t in (3, 10, 30, 100, 300, 1000) if lo / 1.6 < t < hi * 1.6]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.annotate(
        "Constant probabilities",
        (1, 100),
        xycoords=("axes fraction", "data"),
        xytext=(-2, -9),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=10.5,
        color=mute,
    )
    ax.set_yticks(range(85, 101, 5))
    ax.set_ylim(84, 102)
    return d


def nested(ax):
    """Relative loss for teams of two to four among the 400 authors, one thin line per split."""
    d = pd.read_csv(RESULTS / "nested.csv")
    d = (
        d[(d.network == "C") & (d.target == "small")]
        .groupby("split")[["constant", "small", "authors", "orders"]]
        .sum()
    )
    cols = ["small", "authors", "orders"]
    for _, r in (100 * d[cols].div(d.constant, axis=0)).iterrows():
        ax.plot(range(3), r, color="#9DB4BF", lw=1, zorder=2)
    y = 100 * d[cols].sum() / d.constant.sum()
    ax.plot(range(3), y, color=METHOD["scale"][1], marker="o", ms=9, lw=2.2, mec="white", mew=1, zorder=4)
    for i, v in enumerate(y):
        ax.annotate(
            f"{v:.1f}",
            (i, v),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=11,
            color=dark(METHOD["scale"][1]),
            weight="bold",
            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85),
            zorder=5,
        )
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    return d


# Centers and radii of the communities in the map, by hand: linked communities lie close to each other. Labels follow the sides.
PLACE = {
    3: (372, 166, 70),
    8: (304, 292, 30),
    5: (330, 414, 55),
    9: (392, 545, 30),
    4: (440, 676, 66),
    10: (590, 128, 25),
    2: (660, 240, 77),
    1: (500, 356, 94),
    7: (668, 452, 39),
    6: (556, 560, 53),
}
SIDES = [3, 8, 5, 9, 4], [10, 2, 1, 7, 6]


def coauthor_map(a, links):
    d = pd.read_csv(RESULTS / "C-authors.csv", keep_default_na=False, na_values=[""])
    topics = pd.read_csv(RESULTS / "C-topics.csv").set_index("group")
    hubs = pd.read_csv(RESULTS / "C-hubs.csv")
    label = pd.read_csv(RESULTS / "C-theme-summary.csv").set_index("group").topic
    K = len(topics)
    assert set(PLACE) == set(range(1, K + 1))
    g = d.Z_group.fillna("Z0").str[1:].astype(int).to_numpy()
    center = np.array([[0, 0]] + [PLACE[k][:2] for k in range(1, K + 1)], float)
    radius = np.array([0] + [PLACE[k][2] for k in range(1, K + 1)], float)
    shown = (g > 0) & (g <= K)
    xy = np.full((len(d), 2), np.nan)
    xy[shown] = d.loc[shown, ["Z_map_x", "Z_map_y"]].to_numpy() * radius[g[shown], None] + center[g[shown]]
    head(a, "A", 21, "Coauthorship communities", f"{shown.sum():,} authors in {K} communities")
    tx(a, 9, 56, "Topic and two hubs", 12, mute, True)
    tx(
        a,
        991,
        56,
        "Bars show the share of authors who collaborated only in teams of three or more",
        12,
        mute,
        False,
        "right",
    )
    rule(a, 9, 73, 991, 73)
    i, j = links
    keep = shown[i] & shown[j]
    i, j = i[keep], j[keep]
    cross = g[i] != g[j]
    e, f = i[cross], j[cross]
    s = np.linspace(0, 1, 30)[None, :, None]
    p, q = xy[e, None], xy[f, None]
    u, v = center[g[e], None] * 0.92 + 0.08 * p, center[g[f], None] * 0.92 + 0.08 * q
    t = v - u
    bend = np.stack((-t[:, :, 1], t[:, :, 0]), axis=2) * (
        0.18 * np.sign(g[e] - g[f])[:, None, None] + np.random.default_rng(4103).normal(0, 0.018, (len(p), 1, 1))
    )
    a.add_collection(
        LineCollection(
            (1 - s) ** 3 * p + 3 * (1 - s) ** 2 * s * (u + bend) + 3 * (1 - s) * s**2 * (v + bend) + s**3 * q,
            colors="#7792A5",
            lw=0.3,
            alpha=0.067,
            zorder=-2,
            rasterized=True,
        )
    )
    for k in range(1, K + 1):
        inside = (g[i] == k) & (g[j] == k)
        a.add_collection(
            LineCollection(
                xy[np.c_[i[inside], j[inside]]], colors=zc[k], lw=0.35, alpha=0.13, zorder=-1, rasterized=True
            )
        )
        a.scatter(*xy[g == k].T, s=1.7, alpha=0.64, fc=zc[k], edgecolors="none", zorder=1, rasterized=True)
        a.scatter(*xy[(g == k) & d.Z_hub].T, s=51, fc=dark(zc[k]), lw=1.25, ec="white", zorder=5)
    for side, order in enumerate(SIDES):
        sign, x0, ha = (1, 9, "left") if not side else (-1, 991, "right")
        for k, y in zip(order, np.linspace(126, 711, len(order))):
            x = x0 + sign * (41 if k > 9 else 37)
            share = topics.only_larger[k] / topics.members[k]
            title = wrap(label["Z" + str(k)])
            shift = 7 * title.count("\n")
            tx(a, x0, y - 27, f"Z{k}", 11.7, dark(zc[k]), True, ha)
            tx(a, x, y - 27, title, 12, dark(zc[k]), True, ha, linespacing=0.97)
            for line, name in enumerate(names(hubs, "Z", k)):
                tx(a, x, y - 5 + 18 * line + shift, name, 11.7, ink, False, ha)
            rule(a, x, y + 33 + shift, x + 119 * sign, y + 33 + shift, "#E0E8EC", 3.0)
            rule(a, x, y + 33 + shift, x + 119 * share * sign, y + 33 + shift, zc[k], 3.0)
            tx(a, x + 131 * sign, y + 33 + shift, f"{share:.0%}", 11.2, dark(zc[k]), True, ha)
            cx, cy, r = PLACE[k]
            x1, x2 = x0 + sign * 224, cx - 0.94 * r * sign
            a.add_patch(
                PathPatch(
                    MPath([(x1, y), (x1 + 25 * sign, y), (x2 - 20 * sign, cy), (x2, cy)], [1, 4, 4, 4]),
                    ec=mix(zc[k], 0.38),
                    fc="none",
                    lw=1.05,
                )
            )


@mpl.rc_context(STYLE)
def coauthorship():
    H = 1100
    fig, a = new(H)
    z = np.load(RESULTS / "C-links.npz")
    coauthor_map(a, (z["i"], z["j"]))
    rule(a, 9, 770, 991, 770)
    head(a, "B", 795, "Time and relative loss", "")
    tx(a, 560, 795, "C", 16, ink, True)
    rule(a, 589, 785, 589, 805, light, 1.3)
    tx(a, 604, 795, "Same 400 authors", 17, ink, True)
    ax = axes(fig, H, 72, 830, 430, 215)
    tradeoff(ax)
    ax.set_xlabel("Seconds on one thread", fontsize=12, color=ink)
    ax.set_ylabel("Relative loss (%)", fontsize=12, color=ink)
    ax = axes(fig, H, 632, 830, 350, 215)
    nested(ax)
    ax.set_ylabel("Relative loss (%)", fontsize=12, color=ink)
    ax.set_xticks(
        range(3),
        ["Small\nnetwork", "All authors,\nteams of 2\u20134", "All authors,\nteams of 2\u201310"],
        fontsize=11.5,
    )
    ax.set_xlim(-0.35, 2.35)
    save(fig, "coauthorship")


@mpl.rc_context(STYLE)
def citations():
    d = pd.read_csv(RESULTS / "D-authors.csv", keep_default_na=False, na_values=[""])
    label = pd.read_csv(RESULTS / "D-theme-summary.csv").set_index("group").topic
    hubs = pd.read_csv(RESULTS / "D-hubs.csv")
    n = len(label) // 2
    u, v = (d[r + "_group"].fillna("X0").str[1:].astype(int).to_numpy() for r in "UV")
    both = (u > 0) & (v > 0) & (u <= n) & (v <= n)
    joint = np.zeros((n, n), int)
    np.add.at(joint, (u[both] - 1, v[both] - 1), 1)
    H = 1135
    fig, a = new(H)
    head(a, "A", 16, "Cited and citing communities", f"{both.sum():,} authors in both roles")
    tx(a, 10, 53, "Cited authors", 14.2, ink, True)
    tx(a, 990, 53, "Citing authors", 14.2, ink, True, "right")
    tx(a, 500, 53, "Authors in the same community in both roles", 12.1, mute, False, "center")
    x1, x2 = 306, 694
    center = lambda k: 104 + 712 * k / (n - 1)
    unit = min(57, 590 / n) / max(joint.sum(0).max(), joint.sum(1).max())
    top = lambda k, m: center(k) - m * unit / 2
    for diagonal in (False, True):
        for i in range(n):
            for j in range(n):
                if (i == j) == diagonal:
                    y1 = top(i, joint[i].sum()) + joint[i, :j].sum() * unit
                    y2 = top(j, joint[:, j].sum()) + joint[:i, j].sum() * unit
                    h = joint[i, j] * unit
                    path = [
                        (x1, y1),
                        (459, y1),
                        (541, y2),
                        (x2, y2),
                        (x2, y2 + h),
                        (541, y2 + h),
                        (459, y1 + h),
                        (x1, y1 + h),
                        (x1, y1),
                    ]
                    a.add_patch(
                        PathPatch(
                            MPath(path, [1, 4, 4, 4, 2, 4, 4, 4, 79]),
                            ec="none",
                            fc=dc[i + 1],
                            alpha=0.65 if diagonal else 0.28,
                        )
                    )
                    if diagonal:
                        tx(
                            a,
                            500,
                            (y1 + y2 + h) / 2,
                            f"{joint[i, j]:,}",
                            12.2,
                            ink,
                            True,
                            "center",
                            bbox=dict(boxstyle="round,pad=.19", fc="white", ec=mix(dc[i + 1], 0.6), lw=0.8),
                            zorder=5,
                        )
    for i in range(n):
        for j, r in enumerate("UV"):
            y = center(i)
            tag = f"{r}{i+1}"
            count = (joint[:, i] if j else joint[i]).sum()
            x, side = (990, "right") if j else (10, "left")
            rect(a, x2 if j else x1 - 8, top(i, count), 8, unit * count, dc[i + 1])
            title = wrap(label[tag])
            lines = title.count("\n")
            y -= 9 + 7 * lines
            inner = x - 36 if j else x + 36
            tx(a, x, y - 7 * lines, tag, 12, dark(dc[i + 1]), True, side)
            tx(a, inner, y, title, 12, dark(dc[i + 1]), True, side, linespacing=0.97)
            tx(a, x, y + 19 + 7 * lines, ", ".join(names(hubs, r, i + 1)), 10.9, ink, False, side)
            tx(
                a,
                x2 - 12 if j else x1 + 12,
                center(i),
                f"{count:,}",
                11.6,
                ink,
                True,
                "right" if j else "left",
                bbox=dict(boxstyle="round,pad=.14", fc="white", ec="none", alpha=0.9),
                zorder=5,
            )
    rule(a, 8, 860, 992, 860)
    head(a, "B", 885, "Pairs of authors with a shared contact", "No fitted model enters")
    s = pd.read_csv(RESULTS / "shared.csv").set_index("role")
    for x, r, name, contact in (
        (62, "U", "Cited authors", "a citing author"),
        (560, "V", "Citing authors", "a cited author"),
    ):
        ax = axes(fig, H, x, 925, 420, 150)
        q = s.loc[r]
        y = 100 * np.array([q.small, q.all_authors, q.all_orders]) / q.pairs
        ax.bar(range(3), y, width=0.52, color=["#B9C8D0", "#6C98A8", METHOD["scale"][1]], zorder=3)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_xticks(
            range(3),
            ["Small\nnetwork", "All authors,\nup to two per side", "All authors,\nup to five per side"],
            fontsize=11.5,
        )
        for k, t in enumerate(y):
            ax.text(k, t + 3, f"{t:.1f}%", ha="center", fontsize=11.5, color=ink, weight="bold")
        ax.set_title(f"{name}: {contact} in common ({q.pairs:,} pairs)", fontsize=12, color=ink, loc="left", pad=8)
    save(fig, "citations")


def main():
    coauthorship()
    citations()


if __name__ == "__main__":
    for name in sys.argv[1:] or ["main"]:
        globals()[name]()
