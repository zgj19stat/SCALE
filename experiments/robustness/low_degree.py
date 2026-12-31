"""Positions of the vertices with few hyperedges when the degree parameters have standard deviation one.

    python -m experiments.robustness.run sd1 --graphs 1-3 --save output/fits
    python -m experiments.robustness.low_degree output/fits [--graphs 1-3] [--out output]

The tenth of the vertices with the lowest degrees is compared with the rest. Every row gives, for one graph and fit, the mean
degree of the lowest tenth and of all vertices, the mean length of the true and of the estimated positions in the lowest
tenth, and the position errors of both groups. The table goes to OUT/robustness/low_degree.csv.
"""
from experiments.common import SEED, generate, parser, split
from experiments.joint.run import ORDERS
from pathlib import Path

import numpy as np
import pandas as pd

from scale.evaluate import alignment


def compare(graph, fits):
    n = len(graph.truth)
    degree = sum(np.bincount(edges.ravel(), minlength=n) for edges in graph.observed.values())
    low = np.argsort(np.argsort(degree, kind="stable")) * 10 // n == 0
    truth = graph.truth[:, 1:]
    for label, theta in fits.items():
        z = theta[:, 1:]
        square = ((z @ alignment(z, truth) - truth)**2).sum(1)
        method, gamma = split(label)
        yield dict(method=method, gamma=gamma, degree_low=degree[low].mean(), degree=degree.mean(),
                   true_length_low=np.linalg.norm(truth[low], axis=1).mean(),
                   length_low=np.linalg.norm(z[low], axis=1).mean(),
                   position_rmse_low=np.sqrt(square[low].mean()), position_rmse_rest=np.sqrt(square[~low].mean()))


def main():
    p = parser(__doc__, graphs="1-3")
    p.add_argument("fits", type=Path, help="folder written by experiments.robustness.run --save")
    p.add_argument("--vertices", type=int, default=10_000)
    a = p.parse_args()
    out = []
    for g in a.graphs:
        graph = generate(a.vertices, ORDERS, SEED + g, degree_sd=1., dyad=12)
        out += [dict(graph=g, **row) for row in compare(graph, dict(np.load(a.fits / f"sd1-{g}.npz")))]
    table = pd.DataFrame(out)
    table["gamma"] = table["gamma"].astype("Int64")
    path = a.out / "robustness" / "low_degree.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
