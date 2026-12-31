"""Counts of the CSCN quoted in Section 1 and Figure 1A.

    python paper/figures/motivation/cscn_counts.py [DATA_DIR]

DATA_DIR holds authors.csv, papers.csv, paper_authors.csv and citations.csv of a CSCN release and is data/CSCN-V2/data by
default. The vertices are the authors in the registry. A present hyperedge of order m is a distinct set of m authors that wrote
at least one paper. A present directed hyperedge is a distinct pair of the full author set of a cited paper and the author set
of a citing paper without the shared authors, with one to five authors on each side.
"""
from collections import defaultdict
from math import comb
from pathlib import Path
import sys

import pandas as pd

DATA = Path(__file__).resolve().parents[3] / "data" / "CSCN-V2" / "data"


def counts(folder=DATA):
    n = len(pd.read_csv(folder / "authors.csv"))
    links = pd.read_csv(folder / "paper_authors.csv")
    teams = links.groupby("paper_id").author_id.apply(frozenset)
    size = teams.map(len)
    papers, orders = defaultdict(int), defaultdict(set)
    for team in teams[size.between(2, 10)]:
        for author in team:
            papers[author] += 1
            orders[author].add(len(team))
    productive = [author for author, count in papers.items() if count >= 5]
    team, directed = teams.to_dict(), set()
    citations = pd.read_csv(folder / "citations.csv")
    for citing, cited in zip(citations.citing_paper_id, citations.cited_paper_id):
        if citing in team and cited in team:
            tail, head = team[cited], team[citing] - team[cited]
            if len(tail) <= 5 and 1 <= len(head) <= 5:
                directed.add((tail, head))
    distinct = set(teams)
    return dict(
        authors=n, papers=len(pd.read_csv(folder / "papers.csv")), smallest_team=size.min(), largest_team=size.max(),
        present={m: sum(len(e) == m for e in distinct) for m in range(2, 11)}, possible={m: comb(n, m) for m in range(2, 11)},
        share_at_most_ten=(size[size >= 2] <= 10).mean(), productive_authors=len(productive),
        share_three_orders=sum(len(orders[a]) >= 3 for a in productive) / len(productive), directed=len(directed),
        possible_directed=sum(comb(n, t) * comb(n - t, h) for t in range(1, 6) for h in range(1, 6)))


if __name__ == "__main__":
    found = counts(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
    present, possible = found.pop("present"), found.pop("possible")
    for m in present:
        print(f"order {m}: present {present[m]:,}, possible {possible[m]:.2e}")
    for name, x in found.items():
        print(f"{name}: {x:,.3f}" if isinstance(x, float) else f"{name}: {x:,}" if x < 1e9 else f"{name}: {x:.2e}")
