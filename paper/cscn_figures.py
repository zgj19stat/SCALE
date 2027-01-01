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
LEAST = dict(Z=5, U=20, V=20)  # distinct teams or citations of the other authors in the maps
FIT = dict(full=("Full likelihood, {} authors", "#A3572A"), scale=("SCALE, 30,045 authors", "#19636D"))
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
    "#4A5157",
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


def axes(fig, H, x, y, w, h):
    """Axes of a map at drawing coordinates (x, y) of the upper left corner."""
    ax = fig.add_axes([x / 1000, 1 - (y + h) / H, w / 1000, h / H], facecolor="#F6F9FA")
    ax.spines[:].set_visible(False)
    ax.set(xticks=[], yticks=[])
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
    H = 1146
    fig, a = new(H)
    z = np.load(RESULTS / "C-links.npz")
    coauthor_map(a, (z["i"], z["j"]))
    rule(a, 9, 770, 991, 770)
    head(a, "B", 795, "Same 400 authors", "Colors and numbers as in A, assigned by the titles of the authors")
    pair(fig, a, H, "C", "Z", zc, 400, 838)
    bars(a, "C", dict(Z="Coauthors"), 838, 68)
    save(fig, "coauthorship")


def mapped(d, r):
    """Authors in the map of a role: in a community shown, with at least LEAST distinct teams or citations."""
    return (d[r + "_shown"].astype(str) == "True") & (d[r + "_hyperedges"] >= LEAST[r])


def spread(ax, xy, width=27, height=16):
    """Moves labels of the given size in points apart until none overlap."""
    unit = np.array([width, height]) * ax.figure.dpi / 72
    z = ax.transData.transform(xy) / unit
    for _ in range(5000):
        d = z[:, None] - z[None]
        near = np.abs(d).max(2) < 1
        np.fill_diagonal(near, False)
        if not near.any():
            break
        for i, j in np.argwhere(np.triu(near)):
            k = (np.abs(d[i, j]) * unit - unit).argmax()
            step = 0.1 * (1.02 - abs(d[i, j, k])) * (1 if d[i, j, k] >= 0 else -1)
            z[i, k] += step
            z[j, k] -= step
    return ax.transData.inverted().transform(z * unit)


def same(ax, kind, r, fit, colors):
    """The authors of the small network in one of the two fits, in the colors of their fields, each linked to the median of its field.

    Medians are shown for fields with at least five of the authors. The SCALE map also shows the other authors in gray.
    """
    q = pd.read_csv(RESULTS / f"same-{kind}.csv").query("role == @r").sample(frac=1, random_state=1)
    at = q[["small_x", "small_y"] if fit == "full" else ["large_x", "large_y"]].to_numpy()
    field = q.field.to_numpy()
    low, high = np.quantile(at, [0.01, 0.99], axis=0)  # a few positions lie outside
    shape = np.array([ax.bbox.width / ax.bbox.height, 1])
    half = 1.06 * ((high - low) / 2 / shape).max() * shape
    (x1, y1), (x2, y2) = (low + high) / 2 - half, (low + high) / 2 + half
    ax.set(xlim=(x1, x2), ylim=(y1, y2))
    if fit == "scale":
        d = pd.read_csv(RESULTS / f"{kind}-authors.csv", keep_default_na=False, na_values=[""])
        d = d[mapped(d, r) & ~d.author_id.isin(q.author_id)]
        ax.scatter(d[r + "_x"], d[r + "_y"], s=1.8, c="#C3CFD6", alpha=0.7, lw=0, rasterized=True, zorder=1)
    ax.plot(0, 0, marker="+", ms=11, mew=1.3, color=mute, zorder=4)
    middle = pd.DataFrame(at).groupby(field).median()
    middle = middle[np.bincount(field)[middle.index] >= 5]
    for g, m in middle.iterrows():
        ax.add_collection(
            LineCollection([(m, p) for p in at[field == g]], colors=colors[g], lw=0.75, alpha=0.36, zorder=2)
        )
    ax.scatter(*at.T, s=19, c=[colors[g] for g in field], lw=0.5, ec="white", zorder=3)
    if fit == "full":
        ax.scatter(*middle.to_numpy().T, s=85, c=[colors[g] for g in middle.index], lw=1.3, ec="white", zorder=5)
    else:
        for g, xy in zip(middle.index, spread(ax, middle.to_numpy(), 21, 14)):
            ax.text(
                *xy,
                f"{r}{g}",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white",
                weight="bold",
                bbox=dict(boxstyle="round,pad=.2", fc=dark(colors[g]), ec="white", lw=1),
                zorder=6,
            )
    print(kind, r, fit, int(((at < [x1, y1]) | (at > [x2, y2])).any(1).sum()), "authors outside the frame")


def shares(kind, r):
    """Percentage of neighbors in the same field in the best fit of each kind, and for random pairs."""
    d = pd.read_csv(RESULTS / f"same-{kind}-summary.csv").query("role == @r")
    name = "coauthor" if kind == "C" else "citation"
    f = pd.read_csv(RESULTS / "fits.csv").query("network == @name and data == 'full' and method == 'scale'")
    m = pd.read_csv(RESULTS / "small.csv").query("network == @kind and method == 'Full'")
    best = dict(full=m.set_index("start").loss.idxmin(), scale=f.set_index("start").objective.idxmin() + 1)
    value = d.set_index(["fit", "start"]).field
    return {k: value[k, s] for k, s in best.items()} | {"chance": d.chance.iloc[0]}


def pair(fig, a, H, kind, r, colors, count, y):
    """Two maps of the same authors side by side."""
    for x, fit in ((8, "full"), (376, "scale")):
        title, color = FIT[fit]
        tx(a, x + 2, y - 13, title.format(count), 12, color, True)
        same(axes(fig, H, x, y, 358, 300), kind, r, fit, colors)


def bars(a, kind, roles, y, step):
    """Share of the five nearest neighbors in the same field, and the share of all pairs in the same field."""
    tx(a, 758, y - 13, "Neighbors in the same field", 12, ink, True)
    block = 3 * step + 38
    y += (300 - block * len(roles) + 38) / 2 + (8 if len(roles) > 1 else 0)
    for r, name in roles.items():
        value = shares(kind, r)
        if len(roles) > 1:
            tx(a, 758, y - 12, name, 12.3, ink, True)
        for k, (fit, label, color) in enumerate(
            (
                ("full", "Full likelihood, small network", FIT["full"][1]),
                ("scale", "SCALE, all authors", FIT["scale"][1]),
                ("chance", "Random pairs of authors", "#8C9EA9"),
            )
        ):
            at = y + k * step
            tx(a, 758, at + 8, label, 10.8, mute)
            rect(a, 758, at + 19, 3.9 * value[fit], 12, color)
            tx(a, 764 + 3.9 * value[fit], at + 25.5, f"{value[fit]:.0f}%", 12.5, color if fit != "chance" else mute, True)
        y += block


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
    H = 1176
    fig, a = new(H)
    head(a, "A", 16, "Cited and citing communities", f"{both.sum():,} authors in both roles")
    tx(a, 10, 53, "Cited authors", 14.2, ink, True)
    tx(a, 990, 53, "Citing authors", 14.2, ink, True, "right")
    tx(a, 500, 53, "Authors in the same community in both roles", 12.1, mute, False, "center")
    x1, x2 = 306, 694
    center = lambda k: 104 + 655 * k / (n - 1)
    unit = min(54, 560 / n) / max(joint.sum(0).max(), joint.sum(1).max())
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
    rule(a, 8, 800, 992, 800)
    head(a, "B", 825, "Same 256 authors", "Cited role. Colors and numbers as in A, assigned by the titles of the authors")
    pair(fig, a, H, "D", "U", dc, 256, 868)
    bars(a, "D", dict(U="Cited authors", V="Citing authors"), 868, 37)
    save(fig, "citations")


def main():
    coauthorship()
    citations()


if __name__ == "__main__":
    for name in sys.argv[1:] or ["main"]:
        globals()[name]()
