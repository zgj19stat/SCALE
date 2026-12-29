"""Other targets at n = 10,000: squared distance, triadic, hyperbolic, directed and two-part (weighted).

For each graph: generate the hypergraph, fit every method with the ridge penalty 0.5 * sum_i ||z_i||^2, evaluate
all fits on one common sample of 1,000,000 possible hyperedges per order, and write one CSV row per method to
OUT/<target>/graph<NNN>.csv, plus one row of graph-level quantities to OUT/<target>/graph<NNN>-graph.csv.
Graph g uses seed 20261211 + g; the reported runs used graphs 1-100 of each target.

    PYTHONPATH=. python experiments/targets/run.py distance --graphs 1-100 --out OUT
    PYTHONPATH=. python experiments/targets/run.py hyperbolic --graphs 1 --methods scale

Methods (all with gamma_m = 4 unless labelled): scale, uniform (uniform sampling with offsets), uniform_ipw
(inverse probability weighting); for the hyperbolic target also scale_unthinned (SCALE with h_m = 1) and
uniform_ipw8, uniform_ipw16.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scale.evaluate import evaluate
from scale.fit import fit
from scale.generate import generate, rng_for
from scale.likelihood import DISTANCE, HYPERBOLIC, INNER, TRIADIC

SEED = 20261211
N = 10_000
SAMPLES = 1_000_000
RIDGE = 1.
TARGETS = {"distance": DISTANCE, "triadic": TRIADIC, "hyperbolic": HYPERBOLIC, "directed": INNER, "weighted": INNER}
UNDIRECTED_ORDERS = (2, 3, 4, 5)
DIRECTED_ORDERS = tuple(product((1, 2, 3), repeat=2))  # (tail size, head size)
COLUMNS = (["target", "graph", "seed", "method", "budget", "rrmse"]
           + [f"rrmse_{k}" for k in UNDIRECTED_ORDERS] + [f"rrmse_{i}_{j}" for i, j in DIRECTED_ORDERS]
           + ["position_rmse", "alpha_rmse", "seconds", "converged", "iterations"]
           + [f"thin_log_C_{m}" for m in (3, 4, 5)] + [f"thin_raw_ratio_{m}" for m in (3, 4, 5)])
GRAPH_COLUMNS = (["target", "graph", "seed", "n", "observed_edges"] + [f"intercept_{k}" for k in UNDIRECTED_ORDERS]
                 + [f"intercept_{i}_{j}" for i, j in DIRECTED_ORDERS])


def methods(target):
    """Method label -> (fit arguments, budget multiplier gamma_m)."""
    out = {"scale": (dict(method="scale"), 4), "uniform": (dict(method="uniform"), 4),
           "uniform_ipw": (dict(method="uniform_ipw"), 4)}
    if target == "hyperbolic":
        out["scale_unthinned"] = (dict(method="scale", apply_thinning=False), 4)
        for g in (8, 16):
            out[f"uniform_ipw{g}"] = (dict(method="uniform_ipw", gamma=g), g)
    return out


def name(key):
    return f"{key[0]}_{key[1]}" if isinstance(key, tuple) else str(key)


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(target, g, out, selected):
    seed = SEED + g
    directed = target == "directed"
    orders = DIRECTED_ORDERS if directed else UNDIRECTED_ORDERS
    graph = generate(N, orders, seed, degree_sd=.5, dyad=12, rank=2, target=TARGETS[target], directed=directed,
                     weighted=target == "weighted", calibration_count=SAMPLES)
    write(out / target / f"graph{g:03d}-graph.csv", GRAPH_COLUMNS, [dict(
        target=target, graph=g, seed=seed, n=N, observed_edges=sum(map(len, graph.observed.values())),
        **{f"intercept_{name(k)}": repr(float(b)) for k, b in graph.beta.items()})])
    available = methods(target)
    labels = [m for m in rng_for(seed, 51).permutation(list(available)) if m in selected]
    fits, rows = {}, {}
    for label in labels:
        config, budget = available[label]
        est, details, _, _ = fit(graph, seed, **config, balance_intercepts=True, ridge=RIDGE, final_steps=520)
        fits[label] = est
        row = dict(target=target, graph=g, seed=seed, method=label.rstrip("0123456789"), budget=budget,
                   seconds=details["seconds"], converged=int(est.optimizer["converged"]),
                   iterations=est.optimizer["iterations"])
        if label == "scale" and target in ("distance", "triadic", "hyperbolic"):
            for m in (3, 4, 5):
                row[f"thin_log_C_{m}"] = details["counts"][str(m)]["log_C_m"]
                row[f"thin_raw_ratio_{m}"] = details["counts"][str(m)]["B_m_raw_over_B_m"]
        rows[label] = row
        print(f"{target} graph {g} {label}: {details['seconds']:.1f} s", flush=True)
    for label, metrics in evaluate(graph, fits, seed, SAMPLES).items():
        rows[label].update(rrmse=metrics["rrmse"], position_rmse=metrics["position_rmse"],
                           alpha_rmse=metrics["alpha_rmse"],
                           **{f"rrmse_{k.strip('()').replace(', ', '_')}": v
                              for k, v in metrics["rrmse_by_order"].items()})
    write(out / target / f"graph{g:03d}.csv", COLUMNS,
          [{k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows.values()])


def graph_range(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=TARGETS)
    p.add_argument("--graphs", type=graph_range, default=graph_range("1-100"))
    p.add_argument("--methods", nargs="+", help="subset of the method labels (default: all)")
    p.add_argument("--out", type=Path, default=Path("targets-output"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for g in a.graphs:
            run(a.target, g, a.out, a.methods or list(methods(a.target)))
