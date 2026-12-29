"""Degree heterogeneity: SCALE, seed-only sampling and uniform sampling at n = 10^4 (supplementary table).

    python experiments/degree/run.py SETTING [--graphs 1-100] [--out FILE]

SETTING is sd0 or sd1 (degree parameters with standard deviation 0 or 1); orders two through nine, mean dyadic
degree 12, rank two, and graph g uses seed 20261211 + g. On each graph we fit SCALE, seed-only sampling and
uniform sampling with offsets at budget ratio 4, in random order and on one thread, with the final fit capped at
520 iterations. The original evaluation (10^6 draws per order shared by all methods) gives first_rrmse,
first_rrmse9 and the position and degree-parameter errors. The reported rrmse and rrmse9 use the numerators from
the common defensive mixture of supplementary.py with the original denominators; for sd1 the denominators of
orders six to nine are re-estimated from the envelope of the tilted truth. Writes one row per graph and method
(default results/degree/records.csv.gz; rows of the other setting in that file are kept).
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
from math import sqrt  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from threadpoolctl import threadpool_limits  # noqa: E402

from scale.evaluate import evaluate  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402
from scale.likelihood import INNER  # noqa: E402
from supplementary import envelope_denominator, mixture_numerators, pooled  # noqa: E402

ORDERS = tuple(range(2, 10))
SEED = 20261211
DEGREE_SD = dict(sd0=0, sd1=1)
METHODS = ("scale", "seed", "uniform")
COLUMNS = ["experiment", "setting", "degree_sd", "graph", "seed", "method", "rrmse", "rrmse9", "first_rrmse",
           "first_rrmse9", "position_rmse", "alpha_rmse", "seconds", "iterations", "converged"]


def one_graph(setting, g):
    seed = SEED + g
    graph = generate(10_000, ORDERS, seed, degree_sd=DEGREE_SD[setting], rank=2, dyad=12, target=INNER)
    fits, details = {}, {}
    for label in map(str, rng_for(seed, 51).permutation(METHODS)):
        fits[label], details[label], _, _ = fit(graph, seed, method=label, final_steps=520)
        print(f"{setting} graph {g} {label}: {details[label]['seconds']:.1f} s", flush=True)
    metrics = evaluate(graph, fits, seed, 1_000_000)
    first = metrics[METHODS[0]]["evaluation_by_order"]
    denominators = {m: first[str(m)]["denominator"]["total"] for m in ORDERS}
    if setting == "sd1":
        for m in (6, 7, 8, 9):
            denominators[m] = envelope_denominator(graph.truth, graph.beta[m], seed, m)
    numerators = {m: mixture_numerators(graph, fits, seed, m) for m in ORDERS}
    rows = []
    for label in METHODS:
        e, opt = metrics[label], details[label]["optimizer"]
        num = {m: numerators[m][label] for m in ORDERS}
        rows.append(dict(experiment="degree", setting=setting, degree_sd=DEGREE_SD[setting], graph=g, seed=seed,
                         method=label, rrmse=repr(pooled(num, denominators)),
                         rrmse9=repr(sqrt(num[9] / denominators[9])), first_rrmse=repr(e["rrmse"]),
                         first_rrmse9=repr(e["rrmse9"]), position_rmse=repr(e["position_rmse"]),
                         alpha_rmse=repr(e["alpha_rmse"]), seconds=repr(details[label]["seconds"]),
                         iterations=opt["iterations"], converged=int(bool(opt["converged"]))))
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
    p.add_argument("setting", choices=DEGREE_SD)
    p.add_argument("--graphs", default="1-100", help="for example 1-100 or 3")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "degree" / "records.csv.gz")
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
