"""Share of the sampled part in the citation fit.

python -m experiments.cscn.draws

At the fitted positions, new draws with four per present hyperedge give, summed over all coordinates, the
variance of the score that comes from the draws and the information. `known` is their ratio when the known
part is summed, as in the fit, `plain` the ratio when the same draws estimate the whole sum. `error` is the
relative standard error of the estimated sum over eight parts.
"""

import csv

import numpy as np
from scipy.special import expit

from experiments.cscn import graphs
from experiments.cscn.citation_fit import normalizer
from scale import difference_tensor as T


def main():
    graph = graphs.source("D")
    observed = graph.observed
    mellin = T.Mellin()
    keys = sorted(observed)
    table = mellin.value, mellin.slope, mellin.low, mellin.grid
    rows = []
    for start in range(3):
        f = np.load(graphs.OUT / f"citation-full-{start}-4.npz")
        w, b = np.ascontiguousarray(f["w"]), f["intercepts"]
        draws = T.make_draws(T.CrossProposal(w, 5, 5), observed, 4.0, 7, 90)
        square = np.zeros(3)
        for i, k in enumerate(keys):
            T._layer(w, expit(b[i]), *draws[k], *table, False, np.zeros_like(w), square)
        total, se = normalizer(graph.n, w, b, observed, 4.0, 9, mellin)
        rows.append(
            dict(
                start=start,
                gamma=4,
                known=square[0] / square[1],
                plain=square[2] / square[1],
                sum=total.sum(),
                error=float(np.sqrt((se**2).sum()) / total.sum()),
            )
        )
        print(rows[-1], flush=True)
    with open(graphs.OUT / "draws.csv", "w", newline="") as g:
        c = csv.DictWriter(g, rows[0])
        c.writeheader()
        c.writerows(rows)


if __name__ == "__main__":
    main()
