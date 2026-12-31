"""Numbers and comparisons written out in the text of Section 5 and of the supplement on the data analysis.

The checks have the form of those in statements.py and read results/cscn and the tables of CSCN V2.
"""
from math import comb
import re

import numpy as np
import pandas as pd

from cscn import RECORDS, SPLITS, records
from statements import DATA, close, read, statement


@statement("43,950 papers in 42 venues from 2005 to 2024", "39,073 had linked authors and 30,356 had two to ten",
           "In the 16 statistics journals", "for 28,442 papers", "agreed for 22,103 papers", "The other 6,339 had fewer",
           "Of 252,839 citations, 25,998 lacked a linked author", "left 9,320 empty citing teams", "Another 26,424 citations",
           "Of the remaining 191,097 citations, 29,217 originally involved a common author", "six with no linked paper",
           "25,718 distinct teams of two to ten authors", "left 173,360 distinct ordered pairs of teams")
def construction():
    papers, venues, coverage = (pd.read_csv(DATA / name) for name in ("papers.csv", "venues.csv", "../coverage/papers.csv"))
    links, citations, registry = (pd.read_csv(DATA / f"{name}.csv") for name in ("paper_authors", "citations", "authors"))
    team = links.groupby("paper_id").author_id.apply(frozenset)
    size = team.map(len)
    journal = venues[(venues.field == "Statistics") & (venues.venue_type == "journal")]
    known = coverage[coverage.paper_id.isin(papers[papers.field == "Statistics"].paper_id) & coverage.byline_n.notna()]
    team = team.to_dict()
    linked = [(team[p], team[q]) for q, p in zip(citations.citing_paper_id, citations.cited_paper_id) if p in team and q in team]
    kept = [(p, q - p, bool(p & q)) for p, q in linked if q - p]
    small = [t for t in kept if len(t[0]) <= 5 and len(t[1]) <= 5]
    years = papers.year
    return ((len(papers), len(venues), years.min(), years.max()) == (43950, 42, 2005, 2024) and len(size) == 39073
            and size.between(2, 10).sum() == 30356 and len(journal) == 16 and len(known) == 28442
            and (known.byline_n == known.linked).sum() == 22103 and (known.byline_n > known.linked).sum() == 6339
            and len(citations) == 252839 and len(citations) - len(linked) == 25998 and len(linked) - len(kept) == 9320
            and len(kept) - len(small) == 26424 and len(small) == 191097 and sum(t[2] for t in small) == 29217
            and len(registry) - links.author_id.nunique() == 6 and len({t[:2] for t in small}) == 173360
            and len({t for t in team.values() if 2 <= len(t) <= 10}) == 25718)


@statement("SCALE had the smallest loss in every split and at every order", "Its loss remained above that of SCALE even with $\\gamma_m=64$",
           "whose own intercepts gave larger losses in every split", "Uniform sampling became worse with more draws",
           "uniform sampling with $\\gamma_m=16$ was worse than constant probabilities", "SCALE was the slowest method here",
           "SCALE and uniform sampling both had a relative loss of", "SCALE and uniform sampling had the same relative loss", "Partitions from different starts")
def held_out():
    co, ci, clock = records("coauthor-loss"), records("citation-loss"), records("timing")
    co["own"] = co.own.fillna(np.inf)  # millions of possible teams with large odds
    co["name"] = co.method + co.gamma.map(lambda g: "" if pd.isna(g) else f"{g:g}")
    split, order = co.groupby(["split", "name"]).loss.sum().unstack(), co.groupby(["order", "name"]).loss.sum().unstack()
    own = co[co.method.isin(["uniform", "orderwise"])].groupby(["split", "name"])[["loss", "own"]].sum()
    total, constant = split.sum(), co[co.method == "scale"].constant.sum()
    seconds = clock[(clock.network == "C") & (clock.data != "full")].groupby(["data", "method"]).seconds.max().unstack()
    tie = 100 * ci.groupby("method").loss.sum() / ci.groupby("method").constant.sum()
    return (list(split.index) == SPLITS and (split.idxmin(axis=1) == "scale").all() and (order.idxmin(axis=1) == "scale").all()
            and min(total.orderwise4, total.orderwise16, total.orderwise64) > total["scale"] and (own.own > own.loss).all()
            and (split.uniform16 > split.uniform4).all() and total.uniform16 > constant
            and (seconds.idxmax(axis=1) == "scale").all() and abs(tie["scale"] - tie["uniform"]) < .005)


@statement("there is less than one team per author, against about 33 hyperedges per vertex in the simulations at $n=10^4$")
def density():
    simulated = read("joint/regular").drop_duplicates("graph").observed_edges.mean() / 1e4
    teams = pd.read_csv(DATA / "paper_authors.csv").groupby("paper_id").author_id.apply(frozenset)
    return len({t for t in teams if 2 <= len(t) <= 10}) < len(records("registry")) and close(simulated, 33, 0)


@statement("draws add less than 0.01\\% of the information", "the draws added less than 0.01\\% of the information",
           "more than three times the number present")
def sampled_part():
    d, f = records("draws"), records("frequent")
    f = f[(f.method == "uniform") & (f.gamma == 16) & (f.order == 4)].iloc[0]
    return list(d.start) == [0, 1, 2] and (d.known < 1e-4).all() and f.absent_likely > 3 * f.present


@statement("the 370 pairs, 138 triples and 20 teams of four", "the 394, 259, 603 and 453 citations",
           "1,061,406,500 and 1,065,402,240 possible hyperedges")
def small_networks():
    from experiments.cscn.small import induced
    teams, citations = (tuple(len(E) for _, E in sorted(induced(kind)[2].items())) for kind in "CD")
    possible = sum(comb(400, m) for m in (2, 3, 4)), sum(comb(256, a) * comb(256 - a, b) for a in (1, 2) for b in (1, 2))
    return teams == (370, 138, 20) and citations == (394, 259, 603, 453) and possible == (1061406500, 1065402240)


@statement("the ten communities that contain at least 1\\% of the active authors", "(15,307 of 26,298 overall)",
           "Of its 2,898 authors, 77\\% collaborated only in teams of three or more", "In Z4, 85.1\\% of the authors",
           "against 10.3\\% elsewhere", "Of the 13,981 authors shown in both roles, 9,778 (69.9\\%) belong to the same community",
           "where 1,066 of the 1,249 authors of U5 also belong to V5", "22,291 of 26,298 coauthors",
           "17,625 of 17,839 cited authors and 18,967 of 19,165 citing authors")
def communities():
    c, d = (records(f"{kind}-authors") for kind in "CD")
    shown = {r: x[x[f"{r}_shown"].astype(str) == "True"] for r, x in (("Z", c), ("U", d), ("V", d))}
    active = {r: (x[f"{r}_hyperedges"] > 0).sum() for r, x in (("Z", c), ("U", d), ("V", d))}
    topics = records("C-topics").set_index("group")
    label = records("C-theme-summary").set_index("group").loc["Z4"]
    both = d.loc[shown["U"].index.intersection(shown["V"].index)]
    same = both.U_group.str[1:] == both.V_group.str[1:]
    strongest = same.groupby(both.U_group).agg(["sum", "size"])
    return ([len(shown[r]) for r in "ZUV"] == [22291, 17625, 18967] and [active[r] for r in "ZUV"] == [26298, 17839, 19165]
            and len(topics) == 10 and topics.members.min() >= .01 * active["Z"]
            and ((c.Z_hyperedges > 0) & (c.Z_contacts_small == 0)).sum() == 15307 and topics.members[4] == 2898
            and close(100 * topics.only_larger[4] / topics.members[4], 77, 0)
            and close(100 * label.in_hits / label.in_total, 85.1, 1) and close(100 * label.out_hits / label.out_total, 10.3, 1)
            and (len(both), same.sum()) == (13981, 9778) and tuple(strongest.loc["U5"]) == (1066, 1249)
            and (strongest["sum"] / strongest["size"]).idxmax() == "U5")


@statement("title words for 27 topics", "Each topic in a label is more common in its community than in any other of the same role",
           "in at least a quarter of their titles")
def labels():
    from experiments.cscn.themes import SHARE, VOCAB, match, topics, verify
    verify(RECORDS)
    titles = pd.read_csv(DATA / "papers.csv").set_index("paper_id").title
    of = pd.read_csv(DATA / "paper_authors.csv").groupby("author_id").paper_id.apply(set)
    for kind, roles in (("C", "Z"), ("D", "UV")):
        a, h = records(f"{kind}-authors"), records(f"{kind}-hubs")
        for r in roles:
            order = [f"{r}_robust_contacts", f"{r}_contacts", f"{r}_hyperedges", "author_id"]
            shown = a[a[f"{r}_shown"].astype(str) == "True"].sort_values(order, ascending=[False] * 3 + [True])
            for g, members in shown.groupby(f"{r}_group"):
                found = []
                for i in members.author_id:
                    words = [bool(match(titles[p], topics(r, g[1:]))) for p in of[i]]
                    found += [i] * (np.mean(words) >= SHARE)
                    if len(found) == 2:
                        break
                if found != h[(h.role == r) & (h.group == int(g[1:]))].sort_values("rank").author_id.tolist():
                    return False
    return len(VOCAB) == 27 and SHARE == .25


@statement("lists the 59 authors in both the top 0.2\\%", "($R\\geq524$)", "($h\\geq9$)",
           "\\textit{David B. Dunson} was a hub in all three", "15,307 of 26,298")
def frequent_authors():
    a = records("registry")
    top = a[a.appendix.astype(str) == "True"]
    count = [int(np.ceil(share * len(a))) for share in (.002, .01)]
    cut = [np.sort(a[k])[-c] for k, c in zip("Rh", count)]
    hubs = pd.concat([records(f"{kind}-hubs") for kind in "CD"]).groupby("author_id").role.nunique()
    names = [re.sub(r" \[.*", "", x) for x in top.display[top.author_id.isin(hubs.index[hubs == 3])]]
    return len(top) == 59 and cut == [524, 9] and ((a.R >= 524) & (a.h >= 9)).sum() == 59 and names == ["David B. Dunson"]
