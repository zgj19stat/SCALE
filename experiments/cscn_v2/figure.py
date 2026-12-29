"""Final figures, in native PDF with selectively rasterized point and edge layers."""

from .corpus import R, OUT, pd, np
from .projection import adjacency,graph,coords,sp
from .run import data as inputs
F=OUT/'paper'/'Figures'
P=OUT/'preview'
for d in [F,P]:d.mkdir(parents=True,exist_ok=True)
from matplotlib import use

use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "lines.solid_capstyle": "round",
    }
)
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
    "#407F8B", "#91613D", "#696A9C",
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
    fig.savefig(
        F / (name + ".pdf"),
        dpi=420,
        metadata={"Creator": "CSCN post hoc analysis", "CreationDate": None},
    )
    fig.savefig(P / (name + ".png"), dpi=195)
    fig.savefig(P / (name + "-check.png"), dpi=108)
    plt.close(fig)


def head(a, i, y, title, note):
    tx(a, 8, y, i, 16, ink, True)
    rule(a, 37, y - 10, 37, y + 10, light, 1.3)
    tx(a, 52, y, title, 17, ink, True)
    tx(a, 992, y, note, 12, mute, False, "right")


def guide(a, x, y, r, col):
    a.add_patch(
        Circle(
            (x, y),
            r,
            facecolor="none",
            edgecolor=col,
            linewidth=1.05,
            ls=(0, (2, 2)),
            zorder=14,
        )
    )



def data(kind):
    global df,N,idx,topics,leaders,G
    df=pd.read_csv(R/(kind+'-persons.csv'))
    N=len(df)
    idx=dict(zip(df.author_id,df.index))
    t=pd.read_csv(R/(kind+'-topics.csv'))
    labels=pd.read_csv(R/(kind+'-theme-summary.csv')).set_index('group').topic
    t['topic']=(t.role+t.group.astype(str)).map(labels)
    topics=t.set_index(['role','group'])
    leaders=pd.read_csv(R/(kind+'-hubs.csv'))
    G={r:df[r+'_group'].str.slice(1).fillna('0').astype(int).to_numpy() for r in ('Z' if kind=='C' else 'UV')}

def labels(r,i):
    # Preserve the registry suffix only if two displayed hubs have the same name.
    names=leaders.loc[leaders.role==r,"name"].str.split(" [",regex=False).str[0]
    selected=leaders[(leaders.role==r)&(leaders.group==i)].sort_values("rank")
    return [v["name"] if (names==names[j]).sum()>1 else names[j] for j,v in selected.iterrows()]

def coauthor():
    data('C')
    assert len(topics)==12 and df.Z_shown.sum()==22020
    fig, a = new(1138)
    head(
        a,
        "A",
        21,
        "Coauthorship across team sizes",
        "22,020 authors in 12 communities",
    )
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
    # Layout coordinates in panel A are a drawing aid, separate from fitted positions in panel B.
    left = [9, 1, 3, 6, 10, 11]
    right = [7, 8, 2, 5, 4, 12]
    center = {
        9: (360, 127, 40),
        1: (424, 218, 74),
        3: (358, 342, 65),
        6: (448, 430, 51),
        10: (360, 522, 40),
        11: (424, 608, 39),
        7: (583, 137, 47),
        8: (669, 216, 45),
        2: (569, 314, 72),
        5: (665, 411, 54),
        4: (567, 523, 65),
        12: (666, 607, 37),
    }
    # The FR algorithm can amplify tiny platform differences. Match on author and group.
    lay = pd.read_csv(inputs.ROOT / "paper/figures/coauthorship-layout.csv")
    fresh = pd.read_csv(R / "layout.csv")
    assert not lay.author_id.duplicated().any()
    assert dict(zip(lay.author_id, lay.group)) == dict(zip(fresh.author_id, fresh.group))
    g = G["Z"]
    xy = np.full((N, 2), np.nan)
    for i, (x, y, r) in center.items():
        z = lay[lay.group == i]
        xy[z.author_id.map(idx).values] = z[["x", "y"]].values * r + [x, y]
    # Plot each actual cross-community dyad once, bundled near both centers.
    pairs=sp.triu(adjacency('C','flat'),1,format='coo')
    good=(g[pairs.row]<=len(center))&(g[pairs.col]<=len(center))
    rows,cols=pairs.row[good],pairs.col[good]
    assert (g[rows]>0).all() and (g[cols]>0).all()
    c = np.array([[0, 0]] + [center[k][:2] for k in range(1, len(center)+1)])
    cross = g[rows] != g[cols]
    e, f = rows[cross], cols[cross]
    s = np.linspace(0, 1, 30)[None, :, None]
    rng = np.random.default_rng(4103)
    p = xy[e, None]
    q = xy[f, None]
    u = c[g[e], None] * 0.92 + 0.08 * p
    v = c[g[f], None] * 0.92 + 0.08 * q
    d = v - u
    bend = np.stack((-d[:, :, 1], d[:, :, 0]), axis=2) * (
        0.18 * np.sign(g[e] - g[f])[:, None, None]
        + rng.normal(0, 0.018, size=(len(p), 1, 1))
    )
    lines = (
        (1 - s) ** 3 * p
        + 3 * (1 - s) ** 2 * s * (u + bend)
        + 3 * (1 - s) * s**2 * (v + bend)
        + s**3 * q
    )
    a.add_collection(
        LineCollection(
            lines, colors="#7792A5", lw=0.30, alpha=0.067, zorder=-2, rasterized=True
        )
    )
    for i in center:
        sel = (g[rows] == i) & (g[cols] == i)
        links = xy[np.c_[rows[sel], cols[sel]]]
        a.add_collection(
            LineCollection(
                links, colors=zc[i], lw=0.35, alpha=0.13, zorder=-1, rasterized=True
            )
        )
        local = xy[g == i]
        a.scatter(
            *local.T,
            s=1.7,
            alpha=0.64,
            fc=zc[i],
            edgecolors="none",
            zorder=1,
            rasterized=True,
        )
        hu = leaders[(leaders.role == "Z") & (leaders.group == i)]
        hx, hy = xy[hu.author_id.map(idx)].T
        a.scatter(hx, hy, s=51, fc=dark(zc[i]), lw=1.25, ec="white", zorder=5)
    for side, order in enumerate([left, right]):
        for i, y in zip(order, np.linspace(128, 619, len(order))):
            x0 = 9 if not side else 991
            d = 1 if not side else -1
            ha = "left" if not side else "right"
            topic = topics.loc["Z", i]
            p = topic.absent_cap2 / topic.members
            x = x0 + d * 37
            tx(a, x0, y - 27, "Z" + str(i), 11.7, dark(zc[i]), True, ha)
            title = topic.topic.replace(" & measurement", " &\nmeasurement")
            tx(a, x, y - 27, title, 12.0, dark(zc[i]), True, ha, linespacing=1.0)
            shift = 7 if "\n" in title else 0
            labs = labels("Z", i)
            for j, l in enumerate(labs):
                tx(a, x, y - 5 + 18 * j + shift, l, 11.7, ink, False, ha)
            rule(a, x, y + 33 + shift, x + 119 * d, y + 33 + shift, "#E0E8EC", 3.0)
            rule(a, x, y + 33 + shift, x + 119 * p * d, y + 33 + shift, zc[i], 3.0)
            tx(a, x + 131 * d, y + 33 + shift, f"{p:.0%}", 11.2, dark(zc[i]), True, ha)
            xx, yy, r = center[i]
            x1 = x0 + (252 if i in (2,3,4,8,10,11,12) else 224) * d
            x2 = xx - 0.94 * r * d
            a.add_patch(
                PathPatch(
                    MPath(
                        [(x1, y), (x1 + 25 * d, y), (x2 - 20 * d, yy), (x2, yy)],
                        [1, 4, 4, 4],
                    ),
                    ec=mix(zc[i], 0.38),
                    fc="none",
                    lw=1.05,
                )
            )
    rule(a,9,678,991,678)
    from .local_figure import draw
    draw(a,'C')
    save(fig,'coauthorship')

if __name__=='__main__':coauthor()
