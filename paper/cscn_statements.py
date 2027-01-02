"""Numbers and comparisons written out in the text of Section 5 and of the supplement on the data analysis.

The checks have the form of those in statements.py and read results/cscn and the tables of CSCN V2.
"""
from itertools import combinations
from math import comb
import re

import numpy as np
import pandas as pd

from cscn import RECORDS, SPLITS, records
from statements import DATA, close, statement


@statement("43,950 papers in 42 venues from 2005 to 2024", "39,073 had linked authors and 30,356 had two to ten",
           "Of 252,839 citations, 25,998 lacked a linked author", "left 9,320 empty citing teams", "Another 26,424 citations",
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
           "realized little of this gain, and more draws improved them by less than one percentage point at best",
           "The sampled fits therefore finished earlier, but no budget reached the accuracy of SCALE", "uniform sampling with $\\gamma_m=4$ took about as long", "about ten percentage points below that of uniform sampling in every split", "both methods took about 43 seconds on average")
def held_out():
    co, ci, clock = records("coauthor-loss"), records("citation-loss"), records("timing")
    co["own"] = co.own.fillna(np.inf)  # millions of possible teams with large odds
    co["name"] = co.method + co.gamma.map(lambda g: "" if pd.isna(g) else f"{g:g}")
    split, order = co.groupby(["split", "name"]).loss.sum().unstack(), co.groupby(["order", "name"]).loss.sum().unstack()
    own = co[co.method.isin(["uniform", "orderwise"])].groupby(["split", "name"])[["loss", "own"]].sum()
    total, constant = split.sum(), co[co.method == "scale"].constant.sum()
    seconds = clock[(clock.network == "C") & (clock.data != "full")].groupby(["data", "method"]).seconds.max().unstack()
    cited = ci.groupby(["split", "method"])[["loss", "constant"]].sum()
    gain = (100 * cited.loss / cited.constant).unstack()
    pair = clock[(clock.network == "D") & (clock.data != "full")].groupby(["data", "method"]).seconds.max().unstack()
    relative = 100 * total / constant
    return (co.loss.notna().all() and ci.loss.notna().all() and list(split.index) == SPLITS and relative[["orderwise4", "uniform4"]].round().eq(92).all()
            and 0 < relative.orderwise4 - relative.orderwise64 < 1 and (split.idxmin(axis=1) == "scale").all() and (order.idxmin(axis=1) == "scale").all()
            and min(total.orderwise4, total.orderwise16, total.orderwise64) > total["scale"] and (own.own > own.loss).all()
            and (split.uniform16 > split.uniform4).all() and total.uniform16 > constant
            and (seconds.idxmax(axis=1) == "scale").all() and (gain.uniform - gain["scale"]).round().eq(10).all()
            and len(pair) == 5 and pair.mean().round().eq(43).all())


@statement("lowered the held-out loss in every split, from", "The communities changed little", "changed the communities little",
           "no present team of nine lies inside one of ten", "expects 117 present teams, against 3,854 in the data", "multiplies the odds by about 160", "close to the indices among the six partitions without nesting effects")
def nesting():
    d, loss, plain = records("nesting"), records("nesting-loss"), records("coauthor-loss")
    split = lambda x, method: x[x.method == method].groupby("split").loss.sum()
    full = d[d.data == "full"]
    best = full[full.objective == full.objective.min()].set_index("order")
    fits = records("fits")
    fits = fits[(fits.network == "coauthor") & (fits.data == "full") & (fits.method == "scale")]
    groups = records("nesting-communities")
    return (loss.loss.notna().all() and sorted(loss.split.unique()) == SPLITS and d.converged.all() and full.start.nunique() == 3
            and (split(loss, "nesting") < split(plain, "scale")).all() and (split(loss, "nesting-degree") < split(plain, "degree")).all()
            and list(best.index) == list(range(2, 9)) and best.inside[2] == 3854 and round(best.without[2]) == 117
            and close((fits.objective.min() - best.objective.iloc[0]) / 1000, 24.4, 1)
            and close(np.exp(best.delta[2]) / 10, 16, 0)
            and groups.communities.tolist() == [9, 10] and groups.ari_active.between(.89, .97).all())


@statement("there is less than one team per author", "with 2.63 teams per author on average", "with 28.1 per author",
           "38\\% of the two-author teams lie inside a larger team")
def density():
    from experiments.cscn import graphs
    n = len(records("registry"))
    teams, citations = graphs.source("C").observed, graphs.source("D").observed
    larger = {pair for m, E in teams.items() if m > 2 for e in E.tolist() for pair in combinations(sorted(e), 2)}
    inside = np.mean([tuple(sorted(e)) in larger for e in teams[2].tolist()])
    return (sum(map(len, teams.values())) < n and close(sum(E.size for E in teams.values()) / n, 2.63, 2)
            and close(sum(len(E) * sum(size) for size, E in citations.items()) / n, 28.1, 1) and close(100 * inside, 38, 0))


@statement("was 78\\% in statistics, 50\\% in computer science, 35\\% in economics and 5\\% in biology",
           "88\\% of the 113 papers with ten linked authors")
def bylines():
    d = pd.read_csv(DATA / "../coverage/papers.csv").merge(pd.read_csv(DATA / "papers.csv"), on="paper_id")
    counted, ten = d[d.byline_n.notna()], d[d.linked == 10]
    share = 100 * (counted.linked == counted.byline_n).groupby(counted.field).mean()
    return (share.round().to_dict() == {"Statistics": 78, "Computer Science": 50, "Economics": 35, "Biology": 5}
            and len(ten) == 113 and close(100 * (ten.field == "Biology").mean(), 88, 0))


@statement("Uniform draws, for example, rarely contain several frequent authors, so little kept the fitted probabilities of such teams small",
           "most members of these absent teams were among the 100 authors with the most teams")
def frequent_teams():
    f = records("frequent")
    f = f[(f.method == "uniform") & (f.gamma == 16) & (f.order == 4)].iloc[0]
    return f.absent_likely > 3 * f.present and float(f.frequent_share) > .5


@statement("All fitted odds were below 0.55")
def small_odds():
    f = records("fits")
    f = f[(f.network == "citation") & (f.data == "full") & (f.method == "scale")]
    return len(f) == 3 and f.odds_bound.max() < .55


@statement("the median cosine between them was 0.985 for the 2,540 authors with at least 20 citations in each role")
def roles():
    a = records("D-authors")
    b = a[(a.U_hyperedges >= 20) & (a.V_hyperedges >= 20)]
    u, v = b[["U_x", "U_y"]].to_numpy(), b[["V_x", "V_y"]].to_numpy()
    cosine = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
    return len(b) == 2540 and close(np.median(cosine), .985, 3)


@statement("with eight, twelve and sixteen directions, the relative held-out losses in the first split")
def enough_directions():
    d = records("directions").set_index("directions")
    loss = 100 * (d.loss / d.constant)[[8, 12, 16]]
    return loss.max() - loss.min() < .1


@statement("teams of three and four lowered the loss by almost seven percentage points",
           "the model predicted the pairs among the 400 worse than constant probabilities, whereas with teams of three and four it predicted them better than the fit to the 400 alone")
def nested_training():
    d = records("nested")
    d = d[(d.network == "C") & (d.order.astype(str) == "2")]
    every, few = (d[d.target == t] for t in ("all", "small"))
    share = {k: 100 * few[k].sum() / few.constant.sum() for k in ("small", "pairs", "authors")}
    return 6.5 < 100 * (every.pairs.sum() - every.authors.sum()) / every.constant.sum() < 7 and share["authors"] < share["small"] < 100 < share["pairs"]


@statement("against 19\\% for random pairs", "In the fits to all authors, close authors had similar titles from every start",
           "In the fits to the small networks, distance and similarity were almost unrelated",
           "In the small fits the fields mix, and in the SCALE fits authors of one field lie closer together")
def same_authors():
    d = pd.concat([records(f"same-{k}-summary") for k in "CD"])
    few, all_ = d[d.fit == "full"], d[d.fit == "scale"]
    return (d.chance.round().eq(19).all() and few.titles.abs().max() < .1 and all_.titles.min() > .3
            and (all_.groupby("role").field.min() > few.groupby("role").field.max() + 5).all())


@statement("the share of coauthors with a shared contact almost quadrupled, and that of cited authors rose from a third to almost nine in ten",
           "Larger teams account for about a fifth of the new links")
def more_links():
    s = records("shared").set_index("role")
    growth = s.all_authors / s.small
    return 3.5 < growth["Z"] < 4 and (1 - s.from_authors / s.new).between(.15, .25).all()


@statement("within the small network a third of the pairs of cited authors shared a citing author, and with all authors almost nine in ten did")
def missing_links():
    s = records("shared").set_index("role").loc["U"]
    return 32 < 100 * s.small / s.pairs < 34 and 87 < 100 * s.all_authors / s.pairs < 90


@statement("from about a third to almost a half for both citation roles", "The gain was largest for fields of moderate size in both citation roles",
           "those in high-dimensional data and machine learning, 90 of the 256, already lay close together in the small fit",
           "those in survival analysis and causal inference lay as if at random",
           "almost half of the neighbors of the latter were from their own field",
           "with 90 of the 256 authors, the share of neighbors in the same field was at least 59\\% in both kinds of fits",
           "with 23 authors, the small fits did no better than a random choice of neighbors, which gives 9\\%, and the SCALE fits reached at least 44\\%")
def fields():
    d, best = records("same-D-fields"), records("same-D-summary").groupby(["role", "fit"]).field
    few, all_ = (best.agg(["min", "max"]).xs(fit, level="fit") for fit in ("full", "scale"))
    cited = d[d.role == "U"].set_index(["field", "fit"]).sort_index()
    authors = cited.authors.groupby("field").first()
    small, large = cited.share[3, "full"], cited.share[3, "scale"]
    size = pd.cut(d.authors, [0, 16, 50, 256], labels=["few", "moderate", "many"])
    w = d.assign(hits=d.share * d.authors).groupby(["role", size, "fit"], observed=True)[["hits", "authors"]].sum()
    gain = (w.hits / w.authors).unstack("fit").eval("scale - full").unstack("role")
    return (few["min"].min() > 30 and few["max"].max() < 40 and all_["min"].min() > 44 and all_["max"].max() < 50
            and (gain.idxmax() == "moderate").all() and authors.sum() == 256 and authors[1] == 90 and authors[3] == 23 and cited.share[1].min() >= 59
            and (round(small.min()), round(small.max()), round(large.min())) == (7, 10, 44) and close(100 * 22 / 255, 9, 0))


@statement("the five authors closest to Paul R. Rosenbaum work on time series or change points, and in the SCALE fit four of the five work on causal inference")
def example():
    d = records("same-D")
    d = d[d.role == "U"].set_index("name")
    found = {}
    for fit in ("small", "large"):
        x = d[[f"{fit}_x", f"{fit}_y"]]
        near = ((x - x.loc["Paul R. Rosenbaum"]) ** 2).sum(axis=1).drop("Paul R. Rosenbaum").nsmallest(5).index
        found[fit] = d.field[near].tolist()
    return set(found["small"]) == {7, 9} and found["large"].count(3) == 4


@statement("The exceptions are not symmetric", "with 854 authors who belong to it only when citing and 582 only when cited",
           "Genomics also gains in the citing role, and survival analysis and causal inference lose",
           "In all of these partitions, with and without the model, more authors belonged to high-dimensional data and machine learning or to genomics only when citing than only when cited, and the opposite held for survival analysis and causal inference",
           "86\\% of the authors cited there also cite there, compared with only about half of those in networks")
def flows():
    d, a = records("flows"), records("D-authors")
    gain = (d.citing - d.cited).groupby([d.partition, d.community]).sum().unstack()
    both = a[(a.U_shown.astype(str) == "True") & (a.V_shown.astype(str) == "True")]
    u, v = (both[f"{r}_group"].str[1:].astype(int) for r in "UV")
    count = {k: (((v == k) & (u != k)).sum(), ((u == k) & (v != k)).sum()) for k in (1, 3, 5)}
    stay = (u == v).groupby(u).mean()
    return (len(gain) == 8 and (gain[[1, 5]] > 0).all(axis=None) and (gain[3] < 0).all()
            and count == {1: (854, 582), 3: (438, 633), 5: (320, 186)} and close(100 * stay[5], 86, 0)
            and stay.idxmax() == 5 and close(stay[12], .5, 1))


@statement("is 40\\% in nonparametric estimation and robust statistics (Z3) and 77\\% in genomics (Z4)", "losing most of Z4 and keeping most of Z3",
           "is the main partner of six of the other nine communities",
           "Genomics and machine learning keep more than 80\\% of their coauthor links inside, Bayesian modeling and causal inference less than two thirds")
def teams():
    a, topics, pairs = records("C-authors"), records("C-topics").set_index("group"), np.load(RECORDS / "C-links.npz")
    share = 100 * topics.only_larger / topics.members
    group = a.Z_group.fillna("Z0").str[1:].astype(int).where(a.Z_shown.astype(str) == "True", 0).to_numpy()
    n = np.zeros((11, 11), int)
    np.add.at(n, (group[pairs["i"]], group[pairs["j"]]), 1)
    inside, n = np.diag(n), np.triu(n + n.T, 1) + np.triu(n + n.T, 1).T
    keep = inside[1:] / (inside + n.sum(1))[1:]
    partner = n[2:, 1:].argmax(1) + 1
    return (close(share[3], 40, 0) and close(share[4], 77, 0) and share.idxmin() == 3 and share.idxmax() == 4
            and (partner == 1).sum() == 6 and set(np.flatnonzero(keep > .8) + 1) == {2, 4} and set(np.flatnonzero(keep < 2 / 3) + 1) == {6, 7})


@statement("the 370 pairs, 138 triples and 20 teams of four", "the 394, 259, 603 and 453 citations",
           "1,061,406,500 and 1,065,402,240 possible hyperedges")
def small_networks():
    from experiments.cscn.small import induced
    teams, citations = (tuple(len(E) for _, E in sorted(induced(kind)[2].items())) for kind in "CD")
    possible = sum(comb(400, m) for m in (2, 3, 4)), sum(comb(256, a) * comb(256 - a, b) for a in (1, 2) for b in (1, 2))
    return teams == (370, 138, 20) and citations == (394, 259, 603, 453) and possible == (1061406500, 1065402240)


@statement("the ten communities that contain at least 1\\% of the active authors", "(15,307 of 26,298 overall)",
           "85.1\\% of the authors in Z4",
           "compared with only 10.3\\% of the other authors", "70.9\\% of the 13,854 authors shown in both roles belong to the same community in both",
           "22,291 of 26,298 coauthors", "17,499 of 17,839 cited authors and 18,837 of 19,165 citing authors")
def communities():
    c, d = (records(f"{kind}-authors") for kind in "CD")
    shown = {r: x[x[f"{r}_shown"].astype(str) == "True"] for r, x in (("Z", c), ("U", d), ("V", d))}
    active = {r: (x[f"{r}_hyperedges"] > 0).sum() for r, x in (("Z", c), ("U", d), ("V", d))}
    topics = records("C-topics").set_index("group")
    label = records("C-theme-summary").set_index("group").loc["Z4"]
    both = d.loc[shown["U"].index.intersection(shown["V"].index)]
    same = both.U_group.str[1:] == both.V_group.str[1:]
    return ([len(shown[r]) for r in "ZUV"] == [22291, 17499, 18837] and [active[r] for r in "ZUV"] == [26298, 17839, 19165]
            and len(topics) == 10 and topics.members.min() >= .01 * active["Z"]
            and ((c.Z_hyperedges > 0) & (c.Z_contacts_small == 0)).sum() == 15307
            and close(100 * label.in_hits / label.in_total, 85.1, 1) and close(100 * label.out_hits / label.out_total, 10.3, 1)
            and len(both) == 13854 and close(100 * same.mean(), 70.9, 1))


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
