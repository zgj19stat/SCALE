"""Numbers and tables of Section 5 and Supplement E, from results/cscn."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import GAP, RESULTS, TABLES, align, integer, panel, row, scientific, seconds, write

RECORDS = Path(os.environ.get("CSCN_RESULTS", RESULTS / "cscn"))
METHODS = [
    ("scale", None, "SCALE", "---"),
    ("orderwise", 4, "Order-by-order", "4"),
    ("orderwise", 16, "Order-by-order", "16"),
    ("orderwise", 64, "Order-by-order", "64"),
    ("uniform", 4, "Uniform", "4"),
    ("uniform", 16, "Uniform", "16"),
    ("degree", None, "No positions", "---"),
]
SPLITS = [4101, 4103, 4104, 4105, 4106]


def records(name):
    return pd.read_csv(RECORDS / f"{name}.csv", keep_default_na=False, na_values=[""])


def pick(data, method, gamma):
    data = data[data.method == method]
    return data if gamma is None else data[data.gamma == gamma]


def bold(values, digits, smallest=True):
    """Cells of one column, the smallest displayed value in bold."""
    text = ["---" if np.isnan(v) else f"{v:,.{digits}f}".replace(",", "{,}") for v in values]
    best = min((float(t.replace("{,}", "")) for t in text if t != "---"), default=np.nan)
    return [
        (
            t
            if t == "---"
            else f"$\\mathbf{{{t}}}$" if smallest and float(t.replace("{,}", "")) == best else f"${t}$"
        )
        for t in text
    ]


def relative(data):
    """Held-out loss as a percentage of the loss under constant probabilities."""
    if data[["loss", "constant"]].isna().any(axis=None):
        raise ValueError("a held-out loss is missing")
    return 100 * data.loss.sum() / data.constant.sum()


def losses():
    """Held-out losses and times by method."""
    co, ci, clock = records("coauthor-loss"), records("citation-loss"), records("timing")
    out, body = {}, []
    groups = [("2", [2]), ("3", [3]), ("4", [4]), ("5--10", range(5, 11))]
    cells = []
    for method, gamma, name, label in METHODS:
        d = pick(co, method, gamma)
        if sorted(d.split.unique()) != SPLITS:
            raise ValueError(f"{method} {gamma}: incomplete splits")
        t = pick(clock[(clock.network == "C") & (clock.data != "full")], method, gamma).seconds
        cells.append(
            [relative(d[d.split == s]) for s in SPLITS]
            + [relative(d)]
            + [relative(d[d.order.isin(g)]) for _, g in groups]
            + [t.mean() if method != "degree" else np.nan]
        )
        if method in ("scale", "degree"):  # the text gives the others in words
            out[f"S5/co/{method}{gamma or ''}/loss"] = f"{relative(d):.1f}"
    columns = [bold(c, 1 if i < 10 else 2) for i, c in enumerate(zip(*cells))]
    body += [panel("Coauthorship", 13)] + [
        row(name, label, *(c[i] for c in columns)) for i, (_, _, name, label) in enumerate(METHODS)
    ]
    cells = []
    for method in ("scale", "uniform"):
        d = ci[ci.method == method]
        if sorted(d.split.unique()) != SPLITS:
            raise ValueError(f"citations, {method}: incomplete splits")
        t = clock[(clock.network == "D") & (clock.data != "full") & (clock.method == method)].seconds
        cells.append([relative(d[d.split == s]) for s in SPLITS] + [relative(d), t.mean()])
        out[f"S5/ci/{method}/loss"] = f"{relative(d):.1f}"
    columns = [bold(c, 1 if i < 6 else 2) for i, c in enumerate(zip(*cells))]
    body += [GAP, panel("Citations", 13)] + [
        row(name, label, *(c[i] for c in columns[:6]), *["---"] * 4, columns[6][i])
        for i, (name, label) in enumerate((("SCALE", "---"), ("Uniform", "4")))
    ]
    write(
        "cscn-loss",
        "tab:cs-loss",
        "Held-out loss as a percentage of the loss under constant probabilities.",
        "Splits 1--5 each hold out a random tenth of the possible hyperedges. Mean divides the sums over the splits, also by order. Time is the mean fitting time in seconds. Bold marks the smallest value in each column.",
        "lrrrrrrrrrrrr",
        "& & \\multicolumn{6}{c}{Split} & \\multicolumn{4}{c}{Order} & \\\\\n\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\nMethod & $\\gamma$ & 1 & 2 & 3 & 4 & 5 & Mean & 2 & 3 & 4 & 5--10 & Time\\\\",
        body,
        "\\footnotesize",
        "2.7pt",
    )
    return out


def fits():
    clock, fit = records("timing"), records("fits")
    out, body = {}, []
    for network, code, name, short in (
        ("coauthor", "C", "Coauthorship", "co"),
        ("citation", "D", "Citations", "ci"),
    ):
        f = fit[(fit.network == network) & (fit.data == "full") & (fit.method == "scale")].set_index("start")
        t = (
            clock[(clock.network == code) & (clock.data == "full") & (clock.method == "scale")]
            .set_index("start")
            .seconds
        )
        if not f.converged.all() or list(f.index) != [0, 1, 2]:
            raise ValueError("three converged fits expected")
        value, time = bold(f.objective, 1), align([seconds(t[s]) for s in f.index])
        for s in f.index:
            body.append(row(name if not s else "", s + 1, integer(int(f.iterations[s])), value[s], f"${time[s]}$"))
        body.append(GAP)
        best = f.objective.idxmin()
        out |= {
            f"S5/{short}/{'minutes' if short == 'co' else 'seconds'}": f"{t[best] / 60:.1f}" if short == "co" else f"{t[best]:.0f}",
            f"S5/{short}/best": str(best + 1),
            f"S5/{short}/spread": f"{100 * (f.objective.max() / f.objective.min() - 1):.{3 if short == 'co' else 2}f}",
        }
    write(
        "cscn-fits",
        "tab:cs-time",
        "SCALE fits to all 30,045 authors from three starts.",
        "The objective is the penalized negative log likelihood, and smaller is better. Times are in seconds. Bold marks the smallest objective for each hypergraph.",
        "lrrrr",
        "Hypergraph & Start & Iterations & Objective & Time\\\\",
        body[:-1],
        place="!htbp",
    )
    return out


def nested():
    d = records("nested")
    out = {}
    c = d[d.network == "C"]
    names = [
        ("small", "Among the 400 authors, orders 2--4"),
        ("pairs", "All authors, order 2"),
        ("authors", "All authors, orders 2--4"),
        ("orders", "All authors, orders 2--10"),
    ]
    cells = {k: [] for k, _ in names}
    if sorted(c.split.unique()) != SPLITS:
        raise ValueError("nested: incomplete splits")
    for target in ("small", "all"):
        for orders in ([2], [3], [4], [2, 3, 4]):
            e = c[(c.target == target) & c.order.astype(int).isin(orders)]
            for k, _ in names:
                cells[k].append(100 * e[k].sum() / e.constant.sum() if e[k].notna().all() else np.nan)
    columns = [bold(v, 1) for v in zip(*cells.values())]
    write(
        "cscn-nested",
        "tab:cs-nested",
        "SCALE fits to different training data, scored on the same held-out teams.",
        "Entries give the held-out loss as a percentage of the loss under constant probabilities, over the five splits. Bold marks the smallest value in each column.",
        "lrrrrrrrr",
        "& \\multicolumn{4}{c}{Teams among the 400 authors} & \\multicolumn{4}{c}{Teams among all authors}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nTraining teams & 2 & 3 & 4 & 2--4 & 2 & 3 & 4 & 2--4\\\\",
        [row(name, *(v[i] for v in columns)) for i, (_, name) in enumerate(names)],
        sep="5pt",
        place="!htbp",
    )
    out |= {f"S5/nested/{k}": f"{cells[k][3]:.1f}" for k in ("small", "authors")}
    e = d[d.network == "D"]
    if sorted(e.split.unique()) != SPLITS:
        raise ValueError("nested citations: incomplete splits")
    out |= {
        f"S5/nested/ci/{k}": f"{100 * e[k].sum() / e.constant.sum():.1f}" for k in ("small", "authors", "orders")
    }
    return out


def nesting():
    """The fits with nesting effects: counts and estimates by order, and the held-out loss with and without the effects."""
    d, loss, plain = records("nesting"), records("nesting-loss"), records("coauthor-loss")
    full = d[d.data == "full"]
    best = full[full.objective == full.objective.min()].set_index("order")
    extended, scale = loss[loss.method == "nesting"], pick(plain, "scale", None)
    if sorted(extended.split.unique()) != SPLITS or not d.converged.all():
        raise ValueError("nesting: incomplete fits")
    lines = []
    for m in range(2, 11):
        known = m in best.index
        f = best.loc[m] if known else None
        a, b = (relative(x[x.order == m]) for x in (scale, extended))
        cells = [integer(int(f.sets)), integer(int(f.inside)), f"{f.without:.1f}" if f.without >= 0.1 else "<0.1", f"{f.delta:.2f}"] if known else ["---"] * 4
        lines.append(row(f"${m}$", *(c if c == "---" else f"${c}$" for c in cells), f"${a:.1f}$", f"${b:.1f}$"))
    write(
        "cscn-nesting",
        "tab:cs-nesting",
        "Coauthorship fits with nesting effects.",
        "The first three columns count the possible teams inside a present team of a higher order, the present teams among them and the expected number of present teams among them in the reported fit, which has no nesting effects. The last two columns give the held-out loss as a percentage of the loss under constant probabilities over the five splits.",
        "rrrrrrr",
        "& \\multicolumn{3}{c}{Inside a larger team} & & \\multicolumn{2}{c}{Held-out loss}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}\nOrder $m$ & Possible & Present & Expected & $\\widehat\\beta_m^{\\mathrm{sub}}$ & Without & With\\\\",
        lines,
        place="!htbp",
    )
    ari = records("nesting-communities").ari_active
    return {
        "S5/co/nesting/loss": f"{relative(extended):.1f}",
        "S5/co/nesting/degree": f"{relative(loss[loss.method == 'nesting-degree']):.1f}",
        "S5/co/nesting/arilo": f"{ari.min():.2f}",
        "S5/co/nesting/arihi": f"{ari.max():.2f}",
    }


def small():
    d = records("small")
    out, body = {}, []
    for code, name, short in (("C", "Coauthorship", "co"), ("D", "Citations", "ci")):
        a = d[(d.network == code) & (d.method == "SCALE")].set_index("start")
        b = d[(d.network == code) & (d.method != "SCALE")].set_index("start")
        starts = list(b.index)
        for i, s in enumerate(starts):
            body.append(
                row(
                    name if not i else "",
                    s,
                    f"${a.loss[s]:,.3f}$".replace(",", "{,}"),
                    f"${b.loss[s]:,.3f}$".replace(",", "{,}"),
                    seconds(a.seconds[s]),
                    f"{b.seconds[s] / 60:.1f}",
                )
            )
        body.append(GAP)
        out |= {
            f"S5/small/{short}/gap": f"${scientific((a.loss[starts] / b.loss - 1).abs().max())}$",
            f"S5/small/{short}/full": f"{b.seconds.mean() / 60:.0f}",
        }
    write(
        "cscn-small",
        "tab:cs-small",
        "SCALE and the full likelihood on two small networks.",
        "Both methods used the same starts. The objective is the penalized negative log likelihood, enumerated over all possible hyperedges at the final estimate.",
        "lrrrrr",
        "& & \\multicolumn{2}{c}{Objective} & \\multicolumn{2}{c}{Time}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nNetwork & Start & SCALE & Full & SCALE (s) & Full (min)\\\\",
        body[:-1],
        place="!htbp",
    )
    return out


def shared():
    d = records("shared").set_index("role")
    body = []
    for role, name in (("Z", "Coauthors"), ("U", "Cited authors"), ("V", "Citing authors")):
        s = d.loc[role]
        shares = [100 * s[k] / s.pairs for k in ("small", "all_authors", "all_orders")]
        larger = 100 * (1 - s.from_authors / s.new)
        body.append(
            row(
                name,
                s.active,
                integer(int(s.pairs)),
                *(
                    f"{integer(int(s[k]))} ({v:.1f}\\%)"
                    for k, v in zip(("small", "all_authors", "all_orders"), shares)
                ),
                integer(int(s.new)),
                f"{larger:.1f}\\%",
            )
        )
    write(
        "cscn-shared",
        "tab:cs-shared",
        "Pairs of authors with a shared contact.",
        "A contact is a coauthor in the first row, a citing author in the second and a cited author in the third. New counts the pairs that share a contact in the last step but not in the first. Larger is the part of them that needs larger teams.",
        "lrrrrrrr",
        "& & & \\multicolumn{3}{c}{Pairs with a shared contact} & &\\\\\n\\cmidrule(lr){4-6}\nRole & Authors & Pairs & Small network & All authors & All team sizes & New & Larger\\\\",
        body,
        "\\footnotesize",
        "3.5pt",
        place="!htbp",
    )


def frequent():
    """Likely absent teams of a sampled likelihood."""
    f = records("frequent")
    f = f[(f.method == "uniform") & (f.gamma == 16) & (f.order == 4)].iloc[0]
    return {
        "S5/frequent/absent": integer(int(f.absent_likely)),
        "S5/frequent/present": integer(int(f.present)),
    }


def communities():
    out = {}
    for code, short in (("C", "co"), ("D", "ci")):
        a = pd.read_csv(RECORDS / f"communities-{code}-ari.csv", index_col=0)
        s = [k for k in a if not k.startswith("flat")]
        f = [k for k in a if k.startswith("flat")]
        inside = a.loc[s, s].to_numpy()[np.triu_indices(len(s), 1)]
        r = records(f"communities-{code}")
        out |= {
            f"S5/{short}/arilo": f"{inside.min():.2f}",
            f"S5/{short}/arihi": f"{inside.max():.2f}",
            f"S5/{short}/arisingle": f"{r[r.weights != 'flat'].single_run_ari.mean():.2f}",
            f"S5/{short}/ariflat": f"{a.loc[f, s].to_numpy().mean():.2f}",
        }
        q = r[r.weights != "flat"]
        out |= {f"S5/{short}/groups": f"{q.shown.min()}--{q.shown.max()}"}
        if code == "D":
            share = 100 * r.same / r.both
            out |= {
                "S5/ci/samelo": f"{share[r.weights != 'flat'].min():.0f}",
                "S5/ci/samehi": f"{share[r.weights != 'flat'].max():.0f}",
                "S5/ci/sameflat": f"{share[r.weights == 'flat'].mean():.0f}",
            }
    return out


def labels():
    """The topics of each label with their shares among the authors, and the hubs with their titles."""
    from experiments.cscn.themes import VOCAB

    note = "Share is the percentage of authors in the community with a word of the topic in a title, and Next is the largest such percentage among the other communities of the same role. The last column gives the titles of a hub with a word of the label and all titles of the hub."
    title = "Topics and hubs of the communities"
    text = []
    for r, code, role in (("Z", "C", "Coauthors"), ("U", "D", "Cited authors"), ("V", "D", "Citing authors")):
        share, summary = records(f"{code}-theme-scores"), records(f"{code}-theme-summary")
        share["share"] = 100 * share.hits / share.members
        here = share[share.group.str[0] == r]
        lines = [panel(role, 7)]
        for x in summary[summary.group.str[0] == r].itertuples():
            keys = x.key.split("+")
            hubs = ((x.hub1, x.h1, x.total1), (x.hub2, x.h2, x.total2))
            if len(lines) > 1:
                lines.append("\\addlinespace[1.5pt]")
            for k, (name, hits, total) in enumerate(hubs):
                cells = ["", "", ""]
                if k < len(keys):
                    q = here[here.key == keys[k]].set_index("group").share
                    cells = [VOCAB[keys[k]]["en"], f"{q[x.group]:.1f}", f"{q.drop(x.group).max():.1f}"]
                first = ["", ""] if k else [x.group, integer(x.members)]
                lines.append(
                    row(first[0], cells[0], first[1], *cells[1:], name.split(" [")[0], f"{hits} of {total}")
                )
        caption = (
            f"\\caption[{title}.]{{{title}. {note}}}\n\\label{{tab:cs-labels}}"
            if r == "Z"
            else f"\\ContinuedFloat\\caption[]{{{title} (continued).}}"
        )
        text.append(
            f"\\begin{{table}}[!htbp]\n\\centering\\footnotesize\n{caption}\n"
            "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrlr@{}}\n\\toprule\n"
            "& Topic & Authors & Share & Next & Hub & Titles\\\\\n\\midrule\n"
            + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
        )
    (TABLES / "cscn-labels.tex").write_text("".join(text))
    return {}


def authors():
    """Authors with high citation counts and their three roles."""
    a = records("registry")
    a = a[a.appendix.astype(str) == "True"].copy()
    for code, roles in (("C", "Z"), ("D", "UV")):
        d = records(f"{code}-authors").set_index("author_id")
        for r in roles:
            active = d[d[f"{r}_hyperedges"] > 0][f"{r}_contacts"]
            a = a.join(d[[f"{r}_{k}" for k in ("group", "shown", "hub", "contacts")]], on="author_id")
            a[f"{r}_pct"] = [100 * (active <= c).mean() if c == c and c > 0 else np.nan for c in a[f"{r}_contacts"]]
    a = a.sort_values(["R", "h", "author_id"], ascending=[False, False, True])
    lines = []
    for i, x in enumerate(a.itertuples()):
        cells = [f"\\textit{{{x.display.split(' [')[0]}}}", integer(int(x.R)), x.h]
        for r in "ZUV":
            n = getattr(x, f"{r}_contacts")
            hyper = getattr(x, f"{r}_hyperedges")
            if not hyper:
                cells += ["--"] * 3
                continue
            group = getattr(x, f"{r}_group") if str(getattr(x, f"{r}_shown")) == "True" else f"{r}+"
            cells += [
                group + ("$^{*}$" if str(getattr(x, f"{r}_hub")) == "True" else ""),
                integer(int(n)),
                f"{getattr(x, f'{r}_pct'):.1f}",
            ]
        lines.append(row(*cells))
    note = "$R$ counts distinct citing papers and $h$ is the $h$-index within the CSCN. Codes refer to Figures~\\ref{M-fig:cs-co} and~\\ref{M-fig:cs-ci}, and a plus sign stands for a smaller community. An asterisk marks a hub and a dash an inactive role. Contacts count distinct coauthors, citing authors and cited authors, respectively. Pct.\\ ranks that count among active authors in the same role, with ties assigned the upper percentile."
    title = "Authors with high citation counts and their three roles in the CSCN"
    head = " & \\multicolumn{2}{c}{Citations} & \\multicolumn{3}{c}{Coauthor} & \\multicolumn{3}{c}{Cited} & \\multicolumn{3}{c}{Citing}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-12}\nAuthor & $R$ & $h$ & Z & Contacts & Pct. & U & Contacts & Pct. & V & Contacts & Pct.\\\\"

    def part(caption, some, stretch):
        body = [x for i, l in enumerate(some) for x in (["\\addlinespace[2pt]"] if i and i % 5 == 0 else []) + [l]]
        return (
            f"\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\\renewcommand{{\\arraystretch}}{{{stretch}}}\n{caption}\n\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}lrrcrrcrrcrr@{{}}}}\n\\toprule\n{head}\n\\midrule\n"
            + "\n".join(body)
            + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
        )

    (TABLES / "cscn-authors.tex").write_text(
        f"\\begin{{table}}[!htbp]\n{part(f'''\\caption[{title}.]{{{title}. {note}}}''' + chr(10) + chr(92) + 'label{tab:cscn-authors}', lines[:26], '1.10')}\\begin{{table}}[p]\n{part(f'''\\ContinuedFloat\\caption[]{{{title} (continued). {note}}}''', lines[26:], '1.17')}"
    )
    hub = a[[f"{r}_hub" for r in "ZUV"]].astype(str).eq("True")
    print(
        len(a),
        "authors",
        int(hub.any(axis=1).sum()),
        "hubs in a role; in all:",
        a.display[hub.all(axis=1)].tolist(),
    )
    return {"S5/authors/hubs": str(int(hub.any(axis=1).sum()))}


def same():
    """Neighbors and titles of the same authors in the fits to the small networks and to all authors."""
    d = pd.concat([records(f"same-{k}-summary") for k in "CD"]).set_index(["role", "fit", "start"])
    small, fit = records("small"), records("fits")
    fit = fit[(fit.data == "full") & (fit.method == "scale")]
    out, body = {}, []
    for role, name, code, network in (("Z", "Coauthors", "C", "coauthor"), ("U", "Cited authors", "D", "citation"), ("V", "Citing authors", "D", "citation")):
        own = small[(small.network == code) & (small.method == "Full")].set_index("start")
        best = {"full": own.loss.idxmin(), "scale": fit[fit.network == network].set_index("start").objective.idxmin() + 1}
        if role == "Z":  # the text gives the others in words
            out |= {f"S5/same/{role}/{k}": f"{d.field[role, k, s]:.0f}" for k, s in best.items()}
        for k, label in (("full", "Full likelihood, small network"), ("scale", "SCALE, all authors")):
            strong = (lambda v: f"$\\mathbf{{{v}}}$") if k == "scale" else (lambda v: f"${v}$")
            cells = [strong(f"{d.field[role, k, s]:.1f}") for s in (1, 2, 3)] + [strong(f"{d.titles[role, k, s]:.2f}") for s in (1, 2, 3)]
            body.append(row(name if k == "full" else "", label, *cells))
        body.append(GAP)
    least, most = (getattr(d.xs(k, level="fit").groupby("role")[["field", "titles"]], f)() for k, f in (("scale", "min"), ("full", "max")))
    if not (least > most).all(axis=None):
        raise ValueError("the SCALE fits are not the better ones from every start")
    write(
        "cscn-same",
        "tab:cs-same",
        "The same authors in the fits to the small networks and to all authors.",
        "Same field is the percentage of the five nearest neighbors in the author's own field, and 19\\% of random pairs are in the same field. Rank correlation is between the closeness of two authors and the similarity of their titles over all pairs. Bold marks the larger value for each role and start.",
        "llrrrrrr",
        "& & \\multicolumn{3}{c}{Same field (\\%)} & \\multicolumn{3}{c}{Rank correlation}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nRole & Fit & Start 1 & 2 & 3 & Start 1 & 2 & 3\\\\",
        body[:-1],
        place="!htbp",
    )
    return out


def main():
    out = {}
    for part in (losses, fits, same, nested, nesting, small, shared, frequent, communities, labels, authors):
        out |= part() or {}
    return out


if __name__ == "__main__":
    print(main())
