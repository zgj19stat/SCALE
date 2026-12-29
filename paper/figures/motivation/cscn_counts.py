"""Counts of present and possible hyperedges in the CSCN coauthorship hypergraph.

The vertices are the authors in the registry. For each order m from two to ten the script prints the number of
present hyperedges (distinct author sets of size m) and of possible hyperedges, the binomial coefficient C(n, m).
Panel A of Figure 1 shows C(n, m) for m = 2, 3, 4 and 10.

The article uses CSCN V2, with n = 30,045. The data at https://github.com/zgj19stat/FOLD are an
earlier version, for which the script prints n = 27,663.

Usage: python cscn_counts.py DATA_DIR
DATA_DIR holds authors.csv and paper_authors.csv of a CSCN release.
"""
import math
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
n = len(pd.read_csv(root / "authors.csv"))
links = pd.read_csv(root / "paper_authors.csv")
teams = set(links.groupby("paper_id").author_id.apply(frozenset))
print(f"authors in the registry: n = {n:,}")
for m in range(2, 11):
    precision = 2 if m == 10 else 1
    print(f"order {m}: present {sum(len(e) == m for e in teams):,}, possible {math.comb(n, m):.{precision}e}")
