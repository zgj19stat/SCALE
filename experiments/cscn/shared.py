"""Shared contacts of the authors in the two small networks, counted in the data without any fit.

    python -m experiments.cscn.shared

A contact of an author is a coauthor (C), a citing author (role U) or a cited author (role V). For every
pair of authors with a contact in the small network we ask whether the two share a contact there, among all
authors at the same orders, and among all authors at all orders. A new link is a pair that gains its first
shared contact in one of the last two steps.
"""

import csv
from itertools import combinations

import numpy as np
import scipy.sparse as sp

from experiments.cscn import graphs
from experiments.cscn.small import SIZE, induced


def contacts(g, limit, ids=None):
    """Zero-one matrix of contacts from the hyperedges up to the size limit, optionally only those among the authors `ids`."""
    keep = np.ones(g.n, bool) if ids is None else np.isin(np.arange(g.n), ids)
    I, J = [], []
    for k, E in g.observed.items():
        if (max(k) if g.directed else k) <= limit:
            E = E[keep[E % g.n].all(1)]
            for i, j in (
                [(i, j) for i in range(k[0]) for j in range(k[0], sum(k))]
                if g.directed
                else combinations(range(k), 2)
            ):
                I.append(E[:, i])
                J.append(E[:, j] - g.n * g.directed)
    I, J = np.concatenate(I), np.concatenate(J)
    M = sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(g.n, g.n))
    M = M if g.directed else M + M.T
    M.data[:] = 1
    return M


def main():
    rows = []
    for kind in "CD":
        g, ids, small = induced(kind)
        limit = SIZE[kind][1]
        steps = contacts(g, limit, ids), contacts(g, limit), contacts(g, 5 if g.directed else 10)
        chosen = np.isin(np.arange(g.n), ids)
        touching = {k: int(chosen[E % g.n].any(1).sum()) for k, E in g.observed.items()}
        for role in "UV" if g.directed else "Z":
            A = [M.T.tocsr() if role == "V" else M for M in steps]
            act = ids[np.asarray(A[0][ids].sum(1)).ravel() > 0]
            linked = []
            for M in A:
                S = (M[act] @ M[act].T).toarray()
                linked.append(S[np.triu_indices(len(act), 1)] > 0)
            new = ~linked[0] & linked[2]
            first = ~linked[0] & linked[1]
            rows.append(
                dict(
                    network=kind,
                    role=role,
                    authors=len(ids),
                    hyperedges=sum(map(len, small.values())),
                    hyperedges_with_an_author=sum(touching.values()),
                    at_these_orders=sum(
                        v for k, v in touching.items() if (max(k) if g.directed else k) <= limit
                    ),
                    active=len(act),
                    pairs=len(new),
                    small=int(linked[0].sum()),
                    all_authors=int(linked[1].sum()),
                    all_orders=int(linked[2].sum()),
                    new=int(new.sum()),
                    from_authors=int(first.sum()),
                )
            )
            print(rows[-1])
    with open(graphs.OUT / "shared.csv", "w", newline="") as f:
        c = csv.DictWriter(f, rows[0])
        c.writeheader()
        c.writerows(rows)


if __name__ == "__main__":
    main()
