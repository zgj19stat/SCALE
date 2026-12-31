"""Size of a Newton step from the SCALE fit, in standard errors.

    python -m experiments.coverage.newton_step [--out output]

The step of vertex i is the inverse of its full information times the full score at the fit. The table
OUT/coverage/newton_step.csv has one row for each of the first twelve replications of experiments/coverage/run.py at n = 2,000 and
the first four at n = 5,000: the median, the 99th percentile and the maximum of the absolute step over all coordinates, and
the degree parameter of the vertex with the largest step.
"""
from experiments.common import OUTPUT
from experiments.coverage.run import covariances, replication
import argparse
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from scale.lattice import Layer

REPLICATIONS = {2000: range(1, 13), 5000: range(1, 5)}


def score(theta, beta, observed):
    """Gradient of the full log likelihood in the degree parameters and positions."""
    n, r = len(theta), theta.shape[1] - 1
    z, out = theta[:, 1:], np.zeros_like(theta)
    for m, b in beta.items():
        c, edges = 1 / sqrt(r * comb(m, 2)), observed[m]
        total = z[edges].sum(1)
        np.add.at(out[:, 0], edges.ravel(), 1.)
        np.add.at(out[:, 1:], edges.ravel(), (c * (total[:, None, :] - z[edges])).reshape(-1, r))
        if m == 2:
            p = expit(b + theta[:, 0][:, None] + theta[:, 0][None] + c * z @ z.T)
            np.fill_diagonal(p, 0.)
            out[:, 0] -= p.sum(1)
            out[:, 1:] -= c * p @ z
            continue
        for q in range(1, 8):       # the series, with finer lattices than the fit
            log_sum, gradient = Layer(n, r, m, q, 1.2, 1e-9, 6., r >= 3, .1).select(theta).value(theta)
            term = (-1)**(q - 1) / q * np.exp(q * b + log_sum) * np.asarray(gradient).reshape(out.shape)
            out -= term
            if np.abs(term).max() < 1e-7:
                break
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUTPUT)
    a = p.parse_args()
    out = []
    for n, replications in REPLICATIONS.items():
        for r in replications:
            graph, estimate, information, details, _ = replication(n, r)
            covariance, _ = covariances(information)
            step = np.einsum("iab,ib->ia", covariance, score(estimate.theta, estimate.beta, graph.observed))
            ratio = np.abs(step / np.sqrt(np.einsum("iaa->ia", covariance)))
            worst = ratio.max(1).argmax()
            median, high, largest = np.quantile(ratio, [.5, .99, 1.])
            out.append(dict(n=n, replication=r, median=median, quantile99=high, maximum=largest,
                            alpha_at_maximum=estimate.theta[worst, 0]))
            print(n, r, f"{median:.4f} {high:.4f} {largest:.4f}", flush=True)
    path = a.out / "coverage" / "newton_step.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(path, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
