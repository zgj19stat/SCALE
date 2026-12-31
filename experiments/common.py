"""Numerical environment, seeds, fits and record files shared by the simulations. Import this module before numpy.

Every fit runs on one thread. The numerical libraries are restricted to code paths that give the same results on all x86-64
processors, since the last bits of a pilot can change all later random draws. NATIVE_NUMERICS=1 lifts the restriction.
"""
import os

os.environ.update({f"{name}_NUM_THREADS": "1" for name in ("OMP", "MKL", "OPENBLAS", "NUMBA")})
if not os.environ.get("NATIVE_NUMERICS"):
    os.environ.update(OPENBLAS_CORETYPE="Haswell", NUMBA_CPU_NAME="generic",
                      NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")

import argparse  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from scale import direct  # noqa: E402
from scale.evaluate import evaluate  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402
from scale.likelihood import DISTANCE, INNER, Estimate, spectral  # noqa: E402
from scale.weights import fit_weights  # noqa: E402

threadpool_limits(1)
SEED = 20261211                 # graph g has seed SEED + g
DRAWS = 1_000_000               # evaluation draws per order
OUTPUT = Path("output")
DETAILS = ("diagnostic_seconds", "drift", "evaluations", "objective", "distant_trials", "nodes", "neglected", "trace", "ratio")


# ---------------------------------------------------------------- fits
def split(label):
    """Method and budget ratio of a label such as scale, uniform16 or cine_refit."""
    method, gamma = re.fullmatch(r"(.*?)(\d*)", label).groups()
    return method, int(gamma) if gamma else None


def fit_scale(graph, seed, *, steps=520, ridge=0., time_diagnostics=True, **options):
    """SCALE from the spectral starting value. The time covers the starting value, the fit, the diagnostics of
    scale.direct.fit unless `time_diagnostics` is false, and the fit of the weights if the graph has weights."""
    start = perf_counter()
    base = min(graph.observed, key=lambda key: (sum(key), key) if isinstance(key, tuple) else (key, key))
    n = len(graph.truth) // (2 if isinstance(base, tuple) else 1)
    rank = graph.truth.shape[1] - 1
    initial = spectral(len(graph.truth), graph.observed[base], rank, rng_for(seed, 20))
    before = perf_counter() - start
    theta, beta, info = direct.fit(graph.observed, n, initial, steps=steps, ridge_z=ridge,
                                   distance=graph.target == DISTANCE, **options)
    fitted = perf_counter()
    if graph.weights is not None:
        fit_weights(n, graph.observed, graph.weights)
    end = perf_counter()
    info["diagnostic_seconds"] = fitted - start - before - info["seconds"]
    info["seconds"] = end - start - (0. if time_diagnostics else info["diagnostic_seconds"])
    return Estimate(theta, beta, {}, graph.target), info


def fit_sampled(graph, seed, method, **options):
    """A fit of scale/fit.py: order-by-order, uniform sampling, CINE or the full likelihood."""
    estimate, details, _, _ = fit(graph, seed, method=method, **options)
    return estimate, dict(details["optimizer"], seconds=details["seconds"], counts=details["counts"])


def fit_all(graph, seed, labels, run):
    """Fits of one graph in random order: run(graph, seed, label) returns an estimate and its details."""
    estimates, details = {}, {}
    for label in map(str, rng_for(seed, 51).permutation(labels)):
        estimates[label], details[label] = run(graph, seed, label)
        print(f"seed {seed} {label}: {details[label]['seconds']:.2f} s, {details[label]['iterations']} iterations",
              flush=True)
    return estimates, details


def warm_up(run, labels, *, orders=(2, 3, 4), **design):
    """Compile the numerical code outside the clocks by short fits of a small graph."""
    graph = generate(60, orders, 7, dyad=6, **design)
    for label in labels:
        run(graph, 7, label, steps=30)
        if label == "scale":        # small orders are listed, so the series needs a run of its own
            fit_scale(graph, 7, steps=3 if design.get("rank") == 4 else 30, exact_limit=0, terms=3)


# ---------------------------------------------------------------- records
def rows(lead, graph, seed, labels, details, errors):
    """One record per fit: errors from scale.evaluate.evaluate, time, iterations, convergence and further details."""
    out = []
    for label in labels:
        method, gamma = split(label)
        e, d = errors[label], details[label]
        by_order = {f"rrmse_{re.sub('[^0-9]+', '_', order).strip('_')}": v for order, v in e["rrmse_by_order"].items()}
        extra = {k: text_keys(d[k]) for k in DETAILS if k in d and method in ("scale", "difference")}
        out.append(dict(lead, seed=seed, method=method, gamma=gamma, observed_edges=sum(map(len, graph.observed.values())),
                        rrmse=e["rrmse"], **by_order,
                        position_rmse=e["position_rmse"], alpha_rmse=e["alpha_rmse"], seconds=d["seconds"],
                        iterations=d["iterations"], converged=int(bool(d["converged"])),
                        details=json.dumps(extra, separators=(",", ":"), default=float) if extra else None))
    return out


def text_keys(value):
    return {str(k): v for k, v in value.items()} if isinstance(value, dict) else value


def write(path, records, keys):
    """Add records to a gzipped CSV file, replacing earlier records with the same keys."""
    new = pd.DataFrame(records)
    if "gamma" in new:
        new["gamma"] = new["gamma"].astype("Int64")
    if path.exists():
        old = pd.read_csv(path)
        same = [old[k].astype(str).isin(new[k].astype(str).unique()) for k in keys]
        kept = old[~pd.concat(same, axis=1).all(axis=1)]
        new = pd.concat([kept, new], ignore_index=True) if len(kept) else new
        if "gamma" in new:
            new["gamma"] = new["gamma"].astype("Int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    new.to_csv(text, index=False, lineterminator="\n")
    with gzip.GzipFile(path, "wb", mtime=0) as stream:
        stream.write(text.getvalue().encode())


# ---------------------------------------------------------------- command line
def numbers(text):
    """1-100, 3 or 1-3,7 as a list of integers."""
    out = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


def parser(doc, graphs="1-100"):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs", type=numbers, default=numbers(graphs), help=f"for example 1-3,7 (default {graphs})")
    p.add_argument("--out", type=Path, default=OUTPUT, help="folder of the records (default output/)")
    return p


__all__ = ["DRAWS", "Estimate", "INNER", "OUTPUT", "SEED", "evaluate", "fit", "fit_all", "fit_sampled", "fit_scale",
           "generate", "numbers", "parser", "rng_for", "rows", "split", "warm_up", "write"]
