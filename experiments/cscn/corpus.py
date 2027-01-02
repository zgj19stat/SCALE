"""Papers and titles behind every author, by role, and the citation counts used for the author table of
Supplement D.

python -m experiments.cscn.corpus          writes registry.csv
"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import ceil

import numpy as np
import pandas as pd

from experiments.cscn import graphs


@lru_cache(maxsize=1)
def corpus():
    """Papers, teams, papers of every author by role (Z coauthor, U cited, V citing), and two views of the citations."""
    papers = {p["paper_id"]: p for p in graphs.rows("papers")}
    people = defaultdict(set)
    for r in graphs.rows("paper_authors"):
        people[r["paper_id"]].add(r["author_id"])
    of = {r: defaultdict(set) for r in "ZUV"}
    disjoint = defaultdict(set)
    cited = defaultdict(set)
    citing = defaultdict(lambda: defaultdict(set))
    for p, team in people.items():
        if 2 <= len(team) <= 10:
            for i in team:
                of["Z"][i].add(p)
    for r in graphs.rows("citations"):
        p, q = r["cited_paper_id"], r["citing_paper_id"]
        if p not in people or q not in people:
            continue
        a, b = people[p], people[q] - people[p]
        if not a & people[q]:
            disjoint[p].add(q)  # citations between papers without a common author
        if 1 <= len(a) <= 5 and 1 <= len(b) <= 5:
            cited[p].update(b)  # citing authors of a cited paper
            for i in a:
                of["U"][i].add(p)
            for i in b:
                of["V"][i].add(q)
                citing[i][q].update(a)  # cited authors of a citing paper, by citing author
    return papers, people, of, disjoint, cited, citing


def written():
    """All papers of every author."""
    of = defaultdict(set)
    for p, team in corpus()[1].items():
        for i in team:
            of[i].add(p)
    return of


def h_index(x):
    return max([0] + [k for k, n in enumerate(sorted(x, reverse=True), 1) if n >= k])


def registry():
    """One row per author: display name, citation counts and number of hyperedges and papers in every role.

    R counts the distinct papers that cite the author and share no author with the cited paper, h is the h-index over these
    citations. The author table holds the authors within the highest 0.2 percent in R and one percent in h, with ties.
    """
    C, D = graphs.source("C"), graphs.source("D")
    ids = list(C.authors)
    names = {r["author_id"]: r["name"] for r in graphs.rows("authors")}
    count = Counter(v.casefold().strip() for v in names.values())
    display = [names[i] + (f" [{i[-5:]}]" if count[names[i].casefold().strip()] > 1 else "") for i in ids]
    papers, people, of, disjoint, _, _ = corpus()
    reach = defaultdict(set)
    impact = defaultdict(list)
    for p, q in disjoint.items():
        for i in people[p]:
            reach[i].update(q)
            impact[i].append(len(q))
    df = pd.DataFrame(
        dict(
            author_id=ids,
            display=display,
            R=[len(reach[i]) for i in ids],
            h=[h_index(impact[i]) for i in ids],
        )
    )
    df["appendix"] = (df.R >= df.R.nlargest(ceil(0.002 * len(ids))).min()) & (
        df.h >= df.h.nlargest(ceil(0.01 * len(ids))).min()
    )
    for r, s in zip("ZUV", [*C.support(), *D.support()]):
        df[r + "_hyperedges"] = s
        df[r + "_papers"] = [len(of[r].get(i, ())) for i in ids]
        np.testing.assert_array_equal(df[r + "_papers"] > 0, s > 0)
    df.to_csv(graphs.OUT / "registry.csv", index=False)
    print(len(df), "authors,", int(df.appendix.sum()), "in the author table")
    return df


if __name__ == "__main__":
    registry()
