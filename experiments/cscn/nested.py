"""What more vertices and higher orders add to the fit of a small network.

    python -m experiments.cscn.nested C 4101        (C coauthorship, D citations; SCALE_OUTPUT holds the fits of the split)

Three SCALE fits to the training part of a held-out split are compared on the same possible hyperedges, those among the authors of
the small network of `small.py` with at most four authors (C) or two authors per side (D):
  small    the authors of the small network and these orders
  authors  all authors and these orders
  orders   all authors and all orders (the fit of `coauthor_fit` or `citation_fit`)
The held-out loss adds the held-out present hyperedges exactly and one tenth of the sum over all possible hyperedges among the
authors. For coauthorship, a fit to teams of two (`pairs`) joins the comparison and all authors are a second target. Before scoring, one intercept per order is set so that every fit expects the training count of that order among these
authors. `constant` gives every possible hyperedge of an order the same probability.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import argparse, csv
from math import comb, log

import numpy as np
from numba import njit

from experiments.cscn import graphs
from experiments.cscn.coauthor_fit import PLAN, RIDGE, sums
from experiments.cscn.small import SIZE, induced
from scale import difference_tensor as T
from scale import direct
from scale.likelihood import INNER, scores
from scale.tensor import risk_size


@njit(fastmath=True)
def moments(U, V):
    """Sum over possible citations with at most two authors per side of sigmoid(f)^q, q = 1, ..., 4, by pair of sizes."""
    n = len(U)
    out = np.zeros((4, 4))
    for a in range(1, 3):
        for b in range(1, 3):
            c = 1 / np.sqrt(a + b)
            q = (a - 1) * 2 + b - 1
            for i in range(n):
                for i2 in range(i + 1 if a == 2 else i, n if a == 2 else i + 1):
                    x0 = c * U[i, 0] * (U[i2, 0] if a == 2 else 1.0)
                    x1 = c * U[i, 1] * (U[i2, 1] if a == 2 else 1.0)
                    for j in range(n):
                        if j == i or j == i2:
                            continue
                        y0 = x0 * V[j, 0]
                        y1 = x1 * V[j, 1]
                        s1 = s2 = s3 = s4 = 0.0
                        if b == 1:
                            p = 1 / (1 + np.exp(-y0 - y1))
                            s1 = p
                            s2 = p * p
                            s3 = s2 * p
                            s4 = s2 * s2
                        else:
                            for l in range(j + 1, n):
                                p = 1 / (1 + np.exp(-y0 * V[l, 0] - y1 * V[l, 1]))
                                p2 = p * p
                                s1 += p
                                s2 += p2
                                s3 += p2 * p
                                s4 += p2 * p2
                            for side in range(a):
                                l = i2 if side else i
                                if l > j:
                                    p = 1 / (1 + np.exp(-y0 * V[l, 0] - y1 * V[l, 1]))
                                    p2 = p * p
                                    s1 -= p
                                    s2 -= p2
                                    s3 -= p2 * p
                                    s4 -= p2 * p2
                        out[q, 0] += s1
                        out[q, 1] += s2
                        out[q, 2] += s3
                        out[q, 3] += s4
    return out


def restrict(observed, ids, n, limit):
    """Hyperedges among the authors `ids`, relabeled."""
    new = np.full(n, -1)
    new[ids] = np.arange(len(ids))
    out = {}
    for k, E in observed.items():
        if (max(k) if isinstance(k, tuple) else k) <= limit:
            F = new[np.asarray(E) % n]
            F = F[(F >= 0).all(1)].copy()
            if isinstance(k, tuple):
                F[:, k[0] :] += len(ids)
            out[k] = np.ascontiguousarray(F, np.int32)
    return out


def constant(cells, train, test):
    q = train / 0.9 / cells
    return -test * log(q) - (0.1 * cells - test) * np.log1p(-q)


def score(kind, x, train, test, size):
    """Held-out loss by order on the possible hyperedges among the authors."""
    out = {}
    if kind == "D":
        S = moments(x[:size], x[size:])
    for i, k in enumerate(sorted(train)):
        N, E = len(train[k]) / 0.9, test[k]
        if kind == "C":
            b, total = sums(x, k, N)
            out[k] = 0.1 * total - float((b + scores(x, E, INNER)).sum())
        else:
            s = N / S[i, 0]
            p = s / (1 + np.exp(-np.prod(x[E], axis=1).sum(1) / np.sqrt(sum(k))))
            total = sum(s ** (q + 1) * S[i, q] / (q + 1) for q in range(4))
            out[k] = 0.1 * total - float((np.log(p) - np.log1p(-p)).sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices="CD")
    p.add_argument("seed", type=int)
    a = p.parse_args()
    _, ids, _ = induced(a.kind)
    size, limit = SIZE[a.kind]
    _, graph, test = graphs.split(a.kind, a.seed)
    n = graph.n
    observed = {k: np.asarray(v) for k, v in graph.observed.items()}
    low = {k: v for k, v in observed.items() if (max(k) if a.kind == "D" else k) <= limit}
    train, held = restrict(observed, ids, n, limit), restrict({k: v for k, v in test.items()}, ids, n, limit)
    init = graphs.initialize(graph)
    fits, info = {}, {}
    at = np.r_[ids, ids + n] if a.kind == "D" else ids
    few = {k: v for k, v in train.items()}
    best = None
    for start in range(1, 7):  # the start with the smallest training objective is kept
        rng = np.random.default_rng(start)
        if a.kind == "C":
            x0 = np.c_[np.zeros(size), rng.normal(0, 0.5, (size, 2))]
            x, _, i = direct.fit(few, size, x0, fraction=0.9, **RIDGE, **PLAN)
            f = i["objective"]
        else:
            e, i, _ = T.fit_tensor(
                few, size, np.abs(rng.normal(0.3, 0.2, (2 * size, 2))), start, 4.0, fraction=0.9
            )
            x = e.w
            f = i["objective"]
        if best is None or f < best:
            best, fits["small"], info["small"] = f, x, i
    if a.kind == "C":
        whole = {}
        whole["pairs"], _, info["pairs"] = direct.fit(
            {2: low[2]}, n, init.copy(), fraction=0.9, **RIDGE, **PLAN
        )
        whole["authors"], _, info["authors"] = direct.fit(low, n, init.copy(), fraction=0.9, **RIDGE, **PLAN)
        whole["orders"] = np.load(graphs.OUT / f"coauthor-{a.seed}-scale-0-4.npz")["theta"]
        fits |= {k: x[at] for k, x in whole.items()}
    else:
        e, info["authors"], _ = T.fit_tensor(low, n, np.abs(init[:, 1:]), graphs.SEED, 4.0, fraction=0.9)
        fits["authors"] = e.w[at]
        fits["orders"] = np.load(graphs.OUT / f"citation-{a.seed}-0-4.npz")["w"][at]
    rows = []
    targets = {"small": (fits, train, held, size)} | (
        {"all": (whole, low, {m: np.asarray(test[m]) for m in low}, n)} if a.kind == "C" else {}
    )
    for target, (xs, here, there, count) in targets.items():
        L = {
            name: score(a.kind, x, {m: v for m, v in here.items() if m == 2 or name != "pairs"}, there, count)
            for name, x in xs.items()
        }
        for k in sorted(here):
            rows.append(
                dict(
                    network=a.kind,
                    split=a.seed,
                    target=target,
                    order="-".join(map(str, k)) if a.kind == "D" else k,
                    train=len(here[k]),
                    test=len(there[k]),
                    **{name: L.get(name, {}).get(k, np.nan) for name in fits},
                    constant=constant(
                        risk_size(count, k) if a.kind == "D" else comb(count, k), len(here[k]), len(there[k])
                    ),
                )
            )
    with open(graphs.OUT / f"nested-{a.kind}-{a.seed}.csv", "w", newline="") as f:
        c = csv.DictWriter(f, rows[0])
        c.writeheader()
        c.writerows(rows)
    np.savez(graphs.OUT / f"nested-{a.kind}-{a.seed}.npz", ids=ids, **fits)
    for r in rows:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    print({k: round(v["seconds"], 1) for k, v in info.items()}, flush=True)


if __name__ == "__main__":
    main()
