"""Joint recovery under the inner-product model with orders two through nine (Table 1 and Figure 3D-E).

    python experiments/joint/run.py SETTING [--graphs 1-100] [--methods scale4,uniform4] [--out FILE]

SETTING is one of
  regular  n = 10^4, regular dyadic participation: SCALE at gamma 4, 16, 64, seed completion at gamma 4 and
           uniform sampling with offsets at gamma 4, 8, ..., 256 (Table 1 uses gamma 4, Figure 3D-E all);
  weak     n = 10^4, weak dyadic participation: SCALE, seed completion and uniform sampling at gamma 4;
  large    n = 10^5, regular dyadic participation: the same three methods, final fit capped at 1040 iterations.
Gamma applies to orders three through nine; the dyadic layer always uses gamma 4. Graph g uses seed 20261211 + g.
Every fit runs on one thread, the methods of a graph in random order. The fitting time includes the pilots,
sampling and the final fit and excludes generating and evaluating. Errors use 10^6 evaluation draws per order,
shared by all methods of a graph. Writes one row per graph and method (default results/joint/SETTING.csv.gz).
"""
import os

# Fix the numerical backends so that graphs and fits are identical across x86-64 hosts: other OpenBLAS kernels
# or AVX-512 code paths change the last bits of the calibrated intercepts and hence every fit.
os.environ.update(OPENBLAS_CORETYPE="Haswell", NUMBA_CPU_NAME="generic",
                  NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from threadpoolctl import threadpool_limits  # noqa: E402

from fast_inner import fit, warm_up  # noqa: E402
from scale.evaluate import evaluate  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402
from scale.likelihood import INNER  # noqa: E402

ORDERS = tuple(range(2, 10))
SEED = 20261211
GAMMA = 4
SETTINGS = dict(
    regular=dict(n=10_000, dyad=12, final_steps=520,
                 methods=[("scale", g) for g in (4, 16, 64)] + [("seed", 4)]
                 + [("uniform", g) for g in (4, 8, 16, 32, 64, 128, 256)]),
    weak=dict(n=10_000, dyad=4, final_steps=520, methods=[("scale", 4), ("seed", 4), ("uniform", 4)]),
    large=dict(n=100_000, dyad=12, final_steps=1040, methods=[("scale", 4), ("seed", 4), ("uniform", 4)]),
)
COLUMNS = (["setting", "n", "graph", "seed", "method", "gamma", "observed_edges", "rrmse"]
           + [f"rrmse_{m}" for m in ORDERS] + ["position_rmse", "alpha_rmse", "seconds", "iterations", "converged"])


def one_graph(setting, g, methods):
    cfg = SETTINGS[setting]
    seed = SEED + g
    graph = generate(cfg["n"], ORDERS, seed, degree_sd=.5, rank=2, dyad=cfg["dyad"], target=INNER)
    labels = [f"{m}{gamma}" for m, gamma in cfg["methods"] if methods is None or f"{m}{gamma}" in methods]
    fits, details = {}, {}
    for label in rng_for(seed, 51).permutation(labels):
        method, gamma = next((m, x) for m, x in cfg["methods"] if f"{m}{x}" == label)
        fits[label], details[label], _, _ = fit(graph, seed, method=method, gamma=gamma, gamma_dyad=GAMMA,
                                                final_steps=cfg["final_steps"])
        opt = details[label]["optimizer"]
        print(f"{setting} graph {g} {label}: {details[label]['seconds']:.1f} s, objective {opt['objective']!r}, "
              f"{opt['iterations']} iterations", flush=True)
    metrics = evaluate(graph, fits, seed, 1_000_000)
    rows = []
    for label in labels:
        method, gamma = next((m, x) for m, x in cfg["methods"] if f"{m}{x}" == label)
        e, opt = metrics[label], details[label]["optimizer"]
        rows.append(dict(setting=setting, n=cfg["n"], graph=g, seed=seed, method=method, gamma=gamma,
                         observed_edges=sum(map(len, graph.observed.values())), rrmse=repr(e["rrmse"]),
                         **{f"rrmse_{m}": repr(e["rrmse_by_order"][str(m)]) for m in ORDERS},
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
    p.add_argument("setting", choices=SETTINGS)
    p.add_argument("--graphs", default="1-100", help="for example 1-100 or 3")
    p.add_argument("--methods", help="comma-separated labels such as scale4,uniform256; default all")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    first, _, last = a.graphs.partition("-")
    graphs = range(int(first), int(last or first) + 1)
    methods = None if a.methods is None else set(a.methods.split(","))
    out = a.out or ROOT / "results" / "joint" / f"{a.setting}.csv.gz"
    rows = []
    with threadpool_limits(limits=1):
        warm_up()
        for g in graphs:
            rows += one_graph(a.setting, g, methods)
            write(out, rows)


if __name__ == "__main__":
    main()
