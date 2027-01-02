"""Errors of the fits against the mean degree, down to the density of the coauthorship hypergraph.

    python -m experiments.density.run [--graphs 1-10] [--degrees 2.5 5 10 20 40 80 160] [--out output]

The design is that of experiments/joint (n = 10^4, orders two through nine, regular dyadic participation) with all mean degrees
multiplied by one factor, so that a vertex lies in DEGREE hyperedges on average. Fits, penalties and budgets (gamma = 4) are
those of the coauthorship analysis in experiments/cscn/coauthor_fit.py: scale, orderwise, uniform and degree (all positions
zero). `truth` gives the loss of the true probabilities.

loss      expected negative log likelihood of a new hypergraph from the same model, as a percentage of the loss under constant
          probabilities by order. The sum of log(1 + odds) is computed as in SCALE and the sum of p_e times the log odds from
          importance draws.
bins      position error and number of the vertices by their own number of hyperedges
Records go to OUT/density/records.csv.gz.
"""
from experiments.common import INNER, SEED, Estimate, evaluate, generate, parser, rng_for, spectral, write
from experiments.cscn.coauthor_fit import PLAN, RIDGE, fit_sampled, sums
from math import comb, log
from time import perf_counter
import json

import numpy as np

from scale.direct import fit
from scale.evaluate import alignment, candidate_evaluation
from scale.likelihood import scores

N, ORDERS, FULL = 10_000, tuple(range(2, 10)), 152  # mean degree of the design in experiments/joint
DEGREES = (2.5, 5, 10, 20, 40, 80, 160)
METHODS = ("scale", "orderwise", "uniform", "degree")
DRAWS = 300_000
BINS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)


def start(graph, seed):
    """Perturbed spectral start of experiments/cscn/graphs.py."""
    x = spectral(len(graph.truth), graph.observed[2], 2, rng_for(seed, 20))
    x[:, 1:] = np.clip(x[:, 1:], -2., 2.) + rng_for(seed, 25).normal(0., .05, (len(x), 2))
    return x


def run(graph, seed, method):
    n, x = len(graph.truth), start(graph, seed)
    if method == "degree":
        x[:, 1:] = 0.
    if method in ("scale", "degree"):
        theta, beta, info = fit(graph.observed, n, x, **RIDGE, **PLAN)
    else:
        theta, beta, info = fit_sampled(graph.observed, n, x, seed, 4., guided=method == "orderwise")
    return Estimate(theta, beta, {}, INNER), info


def losses(graph, estimates, seed):
    """Expected loss of every estimate and of constant probabilities, summed over the orders."""
    n, out, constant = len(graph.truth), dict.fromkeys(estimates, 0.), 0.
    for m in graph.observed:
        weight, points = [], []
        for edges, w in candidate_evaluation(graph, m, seed, DRAWS):
            points.append(edges)
            weight.append(w * graph.predict(m, edges))
        points, weight = np.concatenate(points), np.concatenate(weight)
        weight *= graph.expected[m] / weight.sum()
        for label, e in estimates.items():
            total = sums(e.theta, m, len(graph.observed[m]), e.beta[m])[1]
            out[label] += total - float(weight @ (e.beta[m] + scores(e.theta, points, INNER)))
        q = len(graph.observed[m]) / comb(n, m)
        constant += -graph.expected[m] * log(q) + comb(n, m) * q
    return {label: 100 * v / constant for label, v in out.items()}


def main():
    p = parser(__doc__, graphs="1-10")
    p.add_argument("--degrees", nargs="+", type=float, default=DEGREES)
    p.add_argument("--vertices", type=int, default=N)
    a = p.parse_args()
    small = generate(60, (2, 3, 4), 7, dyad=6)
    for method in METHODS:
        run(small, 7, method)
    for g in a.graphs:
        seed = SEED + g
        for target in a.degrees:
            graph = generate(a.vertices, ORDERS, seed, dyad=12, density=target / FULL, calibration_count=DRAWS)
            degree = sum(np.bincount(E.ravel(), minlength=a.vertices) for E in graph.observed.values())
            fits = {method: run(graph, seed, method) for method in METHODS}
            estimates = {k: v[0] for k, v in fits.items()} | dict(truth=Estimate(graph.truth, graph.beta, {}, INNER))
            errors, loss = evaluate(graph, estimates, seed, DRAWS), losses(graph, estimates, seed)
            records = []
            for label, e in estimates.items():
                z, truth = e.theta[:, 1:], graph.truth[:, 1:]
                square = ((z @ alignment(z, truth) - truth)**2).sum(1)
                group = np.digitize(degree, BINS) - 1
                bins = {BINS[b]: [int((group == b).sum()), round(float(np.sqrt(square[group == b].mean())), 4)]
                        for b in range(len(BINS)) if (group == b).any()}
                info = fits[label][1] if label in fits else {}
                records.append(dict(degree=target, graph=g, seed=seed, method=label, mean_degree=degree.mean(),
                                    rrmse=errors[label]["rrmse"], rrmse_2=errors[label]["rrmse_by_order"]["2"],
                                    rrmse_9=errors[label]["rrmse_by_order"]["9"],
                                    position_rmse=errors[label]["position_rmse"], loss=loss[label],
                                    seconds=info.get("seconds"), iterations=info.get("iterations"),
                                    converged=int(info["converged"]) if info else None,
                                    bins=json.dumps(bins, separators=(",", ":"))))
            write(a.out / "density" / "records.csv.gz", records, ("degree", "graph"))
            print(g, target, {r["method"]: (round(r["position_rmse"], 3), round(r["rrmse"], 3), round(r["loss"], 1))
                              for r in records}, flush=True)


if __name__ == "__main__":
    main()
