"""Fits of the tensor model to the citation hypergraph, on all data or on the training part of a split.

python -m experiments.cscn.citation_fit full scale [uniform] [--start 0] [--gamma 4] [--directions 12]
python -m experiments.cscn.citation_fit 4101 scale uniform

scale    the sum over all possible hyperedges, without draws
uniform  absent hyperedges drawn with equal probabilities, gamma per present one, with offsets

In each role an author has an activity and a position in the plane. They give the twelve positive coordinates of the tensor:
log u_ik = activity + <direction k, position>, with twelve equally spaced directions. Another number of directions
adds `-directions` and the number to the names of the files. The penalty is half the sum of squares of the
activities and positions. The model, the penalty, the optimizer, its tolerances and the starting value are the same for both methods.
The start takes the activities from the numbers of citations with one cited and one citing author. Start 0 takes the positions from
a spectral embedding of these citations, and any other number draws them from N(0, 1/4). The fits go to the folder named by
SCALE_OUTPUT. Each file holds the activity and the position of every author in the cited role (rows 0..n-1) and in the citing role
(n..2n-1), the intercepts, the time and, for a split, the held-out loss by pair of sizes.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import argparse, csv, json
from math import log

import numpy as np

from experiments.cscn import graphs
from scale.tensor import circle, coordinates, fit, fit_uniform, risk_size, scores, totals

BASIS = circle(12)


def starting(graph, start):
    """Activities with positions from a spectral embedding (start 0) or from independent noise."""
    theta = graphs.initialize(graph)
    if start:
        theta[:, 1:] = np.random.default_rng(start).normal(0, 0.5, (2 * graph.n, 2))
    return theta


def warm(observed, n, x0, basis=BASIS):
    """Compilation, outside the clock."""
    few = {k: v[:50] for k, v in observed.items()}
    fit(few, n, x0, basis, steps=2, first=1)
    fit_uniform(few, n, x0, 1, 1.0, basis, steps=1)


def held_out(n, theta, train, test, beta=None, fraction=0.9, basis=BASIS):
    """Held-out loss by pair of sizes: present held-out hyperedges one by one, the others as their share of the sum over all.

    `loss` uses the intercepts that reproduce the training counts at the fitted parameters, `own` those of the fit.
    """
    x = coordinates(theta, basis)
    counts = {k: len(train[k]) / fraction for k in sorted(train)}
    matched, fitted = totals(n, x, counts), totals(n, x, counts, beta) if beta else None
    rows = []
    for k in counts:
        E = np.ascontiguousarray(test.get(k, np.empty((0, sum(k)))), np.int32)
        s = scores(x, E, np.empty((len(E), x.shape[1]))).sum()
        cells = risk_size(n, k)
        row = dict(tail=k[0], head=k[1], test=len(E))
        for name, t in dict(loss=matched, own=fitted).items():
            if t:
                row[name] = float((1 - fraction) * t[k][1] - t[k][0] * len(E) - s)
        rows.append(row | dict(constant=-len(E) * log(counts[k] / cells) + (1 - fraction) * counts[k]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("methods", nargs="+", choices=("scale", "uniform"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--directions", type=int, default=len(BASIS))
    a = parser.parse_args()
    basis = circle(a.directions)
    graph, test, mask, fraction = graphs.source("D"), None, None, 1.0
    if a.data != "full":
        mask, graph, test = graphs.split("D", int(a.data))
        fraction = 0.9
    observed = {k: np.asarray(v) for k, v in graph.observed.items() if len(v)}
    x0 = starting(graph, a.start)
    warm(observed, graph.n, x0, basis)
    for method in a.methods:
        if method == "scale":
            theta, beta, info = fit(observed, graph.n, x0, basis, fraction=fraction, verbose=True)
        else:
            theta, beta, info = fit_uniform(
                observed, graph.n, x0, graphs.SEED, a.gamma, basis, mask=mask, fraction=fraction
            )
        name = str(graphs.OUT / f"citation-{a.data}-{method}-{a.start}-{a.gamma:g}")
        if len(basis) != len(BASIS):
            name += f"-directions{len(basis)}"
        keys = sorted(beta)
        np.savez(name + ".npz", theta=theta, intercepts=[beta[k] for k in keys], keys=np.array(keys), info=json.dumps(info, default=float))
        print(method, json.dumps(info, default=float), flush=True)
        if test is not None:
            rows = held_out(graph.n, theta, observed, test, beta, fraction, basis)
            with open(name + ".csv", "w", newline="") as f:
                c = csv.DictWriter(f, rows[0])
                c.writeheader()
                c.writerows(rows)
            total = {c: sum(r[c] for r in rows) for c in ("loss", "own", "constant")}
            print(method, a.data, {c: round(100 * total[c] / total["constant"], 2) for c in ("loss", "own")}, flush=True)


if __name__ == "__main__":
    main()
