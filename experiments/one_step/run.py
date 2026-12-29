"""One Newton step at n = 10^4 from three initial estimates (one-step paragraph of the supplement).

    python experiments/one_step/run.py SETTING [--graphs 1-100] [--out FILE]

SETTING is regular or weak (mean dyadic degree 12 or 4); orders two through nine, degree parameters with standard
deviation 0.5, rank two, and graph g uses seed 20261211 + g. On each graph we fit SCALE (budget ratio 4, final fit
capped at 520 iterations) and take one Newton step, with the score and information computed from the retained
possible hyperedges of that fit, from three initial estimates:
  scale_step               the SCALE fit;
  spectral_corrected_step  a spectral estimate of the dyadic layer (clipped logit of the thresholded adjacency),
                           with intercepts at the observed log odds of each order;
  dyadic_corrected_step    the dyadic pilot of the SCALE fit, with the same intercepts at orders three to nine.
The rows also hold the SCALE fit and the spectral estimate themselves. A step's time adds the time of its initial
estimate (for the dyadic and spectral starts, the sampling time of the SCALE fit). Errors use 10^6 evaluation draws
per order shared by all estimates of a graph. Writes one row per graph and estimate
(default results/one_step/records.csv.gz; rows of other settings in that file are kept).
"""
import os

# Fix the numerical backends so that graphs and fits are identical across x86-64 hosts.
os.environ.update(OPENBLAS_CORETYPE="Haswell", NUMBA_CPU_NAME="generic",
                  NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
from math import comb, log  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from threadpoolctl import threadpool_limits  # noqa: E402

from scale.evaluate import evaluate  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402
from scale.likelihood import Estimate, INNER, one_step  # noqa: E402
from scale.onestep import spectral_logit  # noqa: E402

ORDERS = tuple(range(2, 10))
SEED = 20261211
DYAD = dict(regular=12, weak=4)
ESTIMATES = ("scale", "scale_step", "spectral", "spectral_corrected_step", "dyadic_corrected_step")
COLUMNS = (["experiment", "setting", "graph", "seed", "method", "rrmse"] + [f"rrmse{m}" for m in ORDERS]
           + ["position_rmse", "alpha_rmse", "seconds", "iterations", "converged", "finite_information"])


def step(start, layers, prior):
    """One Newton step; blocks without a valid inverse keep their initial value."""
    t = perf_counter()
    updated, covariance = one_step(start, layers)
    return updated, dict(seconds=prior + perf_counter() - t,
                         finite_information=int(np.isfinite(covariance[:, 0, 0]).sum()))


def one_graph(setting, g):
    seed = SEED + g
    n = 10_000
    graph = generate(n, ORDERS, seed, degree_sd=.5, rank=2, dyad=DYAD[setting], target=INNER)
    est, details, _, (layers, _, pilot) = fit(graph, seed, method="scale", final_steps=520, return_layers=True)
    points, info = {"scale": est}, {"scale": dict(seconds=details["seconds"], optimizer=details["optimizer"])}
    t = perf_counter()
    x, intercept = spectral_logit(n, graph.observed[2], 2, rng_for(seed, 35))
    beta = {m: log((len(e) + .5) / (comb(n, m) - len(e) + .5)) for m, e in graph.observed.items()}
    beta[2] = intercept
    points["spectral"] = spectral = Estimate(x, beta, {}, INNER)
    info["spectral"] = dict(seconds=perf_counter() - t)
    design = details["seconds"] - details["final_optimization_seconds"]
    dyadic = Estimate(pilot.theta, beta | pilot.beta, pilot.optimizer, INNER)
    for label, start, prior in (("spectral_corrected_step", spectral, design + info["spectral"]["seconds"]),
                                ("dyadic_corrected_step", dyadic, design), ("scale_step", est, details["seconds"])):
        points[label], info[label] = step(start, layers, prior)
    metrics = evaluate(graph, points, seed, 1_000_000)
    rows = []
    for label in ESTIMATES:
        e, opt = metrics[label], info[label].get("optimizer", {})
        rows.append(dict(experiment="one_step", setting=setting, graph=g, seed=seed, method=label,
                         rrmse=repr(e["rrmse"]), **{f"rrmse{m}": repr(e["rrmse_by_order"][str(m)]) for m in ORDERS},
                         position_rmse=repr(e["position_rmse"]), alpha_rmse=repr(e["alpha_rmse"]),
                         seconds=repr(info[label]["seconds"]), iterations=opt.get("iterations", ""),
                         converged="" if not opt else int(bool(opt["converged"])),
                         finite_information=info[label].get("finite_information", "")))
        print(f"{setting} graph {g} {label}: rrmse {e['rrmse']!r}", flush=True)
    return rows


def write(path, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(text.getvalue().encode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("setting", choices=DYAD)
    p.add_argument("--graphs", default="1-100", help="for example 1-100 or 3")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "one_step" / "records.csv.gz")
    a = p.parse_args()
    first, _, last = a.graphs.partition("-")
    rows = []
    if a.out.exists():
        with gzip.open(a.out, "rt", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["setting"] != a.setting]
    with threadpool_limits(limits=1):
        for g in range(int(first), int(last or first) + 1):
            rows += one_graph(a.setting, g)
            write(a.out, rows)


if __name__ == "__main__":
    main()
