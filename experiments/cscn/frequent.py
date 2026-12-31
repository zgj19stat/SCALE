"""Absent teams to which a fit gives large probabilities.

python -m experiments.cscn.frequent

For the first split and the intercepts of each fit, counts the possible teams of three to five with fitted
probability of at least one half that are absent from the training data, and the share of their members
among the 100 authors with the most teams.
"""

import csv
from math import log

import numpy as np

from experiments.cscn import graphs
from scale.heavy import above

SPLIT, LIMIT, TOP = 4101, 0.5, 100


def main():
    _, train, _ = graphs.split("C", SPLIT)
    degree = sum(np.bincount(E.ravel(), minlength=train.n) for E in train.observed.values())
    top = np.zeros(train.n, bool)
    top[np.argsort(-degree, kind="stable")[:TOP]] = True
    rows = []
    for method, gamma in (
        ("scale", 4),
        ("uniform", 4),
        ("uniform", 16),
        ("orderwise", 4),
        ("orderwise", 16),
        ("orderwise", 64),
    ):
        f = np.load(graphs.OUT / f"coauthor-{SPLIT}-{method}-0-{gamma}.npz")
        beta = dict(zip(f["keys"].tolist(), f["beta"]))
        for m in (3, 4, 5):
            E = np.sort(above(f["theta"], m, 1.0, log(LIMIT / (1 - LIMIT)) - beta[m]), axis=1)
            present = set(map(tuple, np.sort(train.observed[m], axis=1).tolist()))
            absent = np.array([e for e in map(tuple, E.tolist()) if e not in present], int).reshape(-1, m)
            rows.append(
                dict(
                    split=SPLIT,
                    method=method,
                    gamma=gamma,
                    order=m,
                    present=len(present),
                    absent_likely=len(absent),
                    frequent_share=float(top[absent].mean()) if len(absent) else np.nan,
                )
            )
            print(rows[-1], flush=True)
    with open(graphs.OUT / "frequent.csv", "w", newline="") as g:
        c = csv.DictWriter(g, rows[0])
        c.writeheader()
        c.writerows(rows)


if __name__ == "__main__":
    main()
