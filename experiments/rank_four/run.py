"""Recovery with dimension r = 4 for orders two through nine at n = 10^4 (supplementary table of rank four).

    python experiments/rank_four/run.py [--graphs 1-100] [--out FILE]

Each graph has regular dyadic participation (mean dyadic degree 12), degree parameters with standard deviation 0.5
and four-dimensional positions; graph g uses seed 20261211 + g. On each graph we fit SCALE with 144 or 576 Monte
Carlo nodes or the Gauss--Hermite product rule with 6^4 nodes, and uniform sampling with offsets, all at budget
ratio 4, in random order and on one thread, with the final fit capped at 520 iterations. The fitting time includes
the pilots, sampling and the final fit. Errors use 10^6 evaluation draws per order shared by all methods of a
graph. Writes one row per graph and method (default results/rank_four/records.csv.gz).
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
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from threadpoolctl import threadpool_limits  # noqa: E402

from scale.evaluate import evaluate  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402
from scale.likelihood import INNER  # noqa: E402

ORDERS = tuple(range(2, 10))
SEED = 20261211
METHODS = dict(mc144=dict(count=144), mc576=dict(count=576), grid6=dict(grid=6), uniform=dict(method="uniform"))
COLUMNS = (["experiment", "graph", "seed", "method", "observed_edges", "rrmse"] + [f"rrmse{m}" for m in ORDERS]
           + ["position_rmse", "alpha_rmse", "seconds", "iterations", "converged"])


def one_graph(g):
    seed = SEED + g
    graph = generate(10_000, ORDERS, seed, degree_sd=.5, rank=4, dyad=12, target=INNER)
    fits, details = {}, {}
    for label in map(str, rng_for(seed, 51).permutation(tuple(METHODS))):
        fits[label], details[label], _, _ = fit(graph, seed, **METHODS[label], final_steps=520)
        print(f"graph {g} {label}: {details[label]['seconds']:.1f} s", flush=True)
    metrics = evaluate(graph, fits, seed, 1_000_000)
    rows = []
    for label in METHODS:
        e, opt = metrics[label], details[label]["optimizer"]
        rows.append(dict(experiment="rank_four", graph=g, seed=seed, method=label,
                         observed_edges=sum(map(len, graph.observed.values())), rrmse=repr(e["rrmse"]),
                         **{f"rrmse{m}": repr(e["rrmse_by_order"][str(m)]) for m in ORDERS},
                         position_rmse=repr(e["position_rmse"]), alpha_rmse=repr(e["alpha_rmse"]),
                         seconds=repr(details[label]["seconds"]), iterations=opt["iterations"],
                         converged=int(bool(opt["converged"]))))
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
    p.add_argument("--graphs", default="1-100", help="for example 1-100 or 3")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "rank_four" / "records.csv.gz")
    a = p.parse_args()
    first, _, last = a.graphs.partition("-")
    rows = []
    with threadpool_limits(limits=1):
        for g in range(int(first), int(last or first) + 1):
            rows += one_graph(g)
            write(a.out, rows)


if __name__ == "__main__":
    main()
