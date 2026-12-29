"""Comparison with the full likelihood at n = 200, orders 2-4, inner-product target.

For each graph: generate the hypergraph, fit every method with the ridge penalty 0.5 * sum_i ||z_i||^2, evaluate
the fits exactly over all possible hyperedges, and write one CSV row per method to OUT/graph<NNN>.csv. Graph g uses
seed 20261211 + g; the reported runs used graphs 1-100.

    PYTHONPATH=. python experiments/full_likelihood/run.py --graphs 1-100 --out OUT
    PYTHONPATH=. python experiments/full_likelihood/run.py --graphs 1 --methods scale4 uniform4

Methods: full (the full likelihood), scale4, scale16, scale64 (SCALE with gamma_m = 4, 16, 64) and uniform4,
uniform16, uniform64, uniform256 (uniform sampling with offsets); gamma_m is the same at all three orders.
The reported times of the sampling fits come from a run of the sampling methods alone on one host
(results/full_likelihood: column `seconds`; `seconds_original` keeps the time of the run that produced the errors).
"""
import argparse
import csv
from pathlib import Path

from threadpoolctl import threadpool_limits

from scale.evaluate import evaluate
from scale.fit import fit
from scale.generate import generate
from scale.likelihood import INNER

SEED = 20261211
N = 200
ORDERS = (2, 3, 4)
RIDGE = 1.
METHODS = {"full": ("full", None), **{f"scale{g}": ("scale", g) for g in (4, 16, 64)},
           **{f"uniform{g}": ("uniform", g) for g in (4, 16, 64, 256)}}
COLUMNS = ["graph", "seed", "method", "budget", "rrmse", "rrmse_2", "rrmse_3", "rrmse_4", "position_rmse",
           "alpha_rmse", "seconds", "converged", "iterations"]


def run(g, out, labels):
    seed = SEED + g
    graph = generate(N, ORDERS, seed, degree_sd=.5, rank=2, dyad=12, target=INNER)
    fits, rows = {}, {}
    for label in labels:
        method, gamma = METHODS[label]
        est, details, _, _ = fit(graph, seed, method=method, **({} if gamma is None else dict(gamma=gamma)),
                                 ridge=RIDGE, final_steps=520)
        fits[label] = est
        rows[label] = dict(graph=g, seed=seed, method=method, budget=gamma, seconds=details["seconds"],
                           converged=int(est.optimizer["converged"]), iterations=est.optimizer["iterations"])
        print(f"graph {g} {label}: {details['seconds']:.2f} s", flush=True)
    for label, metrics in evaluate(graph, fits, seed, 1_000_000).items():
        rows[label].update(rrmse=metrics["rrmse"], position_rmse=metrics["position_rmse"],
                           alpha_rmse=metrics["alpha_rmse"],
                           **{f"rrmse_{k}": v for k, v in metrics["rrmse_by_order"].items()})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"graph{g:03d}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows.values())


def graph_range(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", type=graph_range, default=graph_range("1-100"))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--out", type=Path, default=Path("full-likelihood-output"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for g in a.graphs:
            run(g, a.out, a.methods)
