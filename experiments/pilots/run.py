"""Refitted against fixed pilots for SCALE and seed-only sampling at n = 10^4 (supplementary pilot table).

    python experiments/pilots/run.py SETTING [--graphs 1-100] [--out FILE]

SETTING is regular or weak (mean dyadic degree 12 or 4); orders two through nine, degree parameters with
standard deviation 0.5, rank two, and graph g uses seed 20261211 + g. On each graph we fit, in random order and
on one thread at budget ratio 4 with the final fit capped at 520 iterations:
  scale_refit  SCALE, whose pilot is updated by 30 iterations on the retained layers before each order from
               four on;
  scale_fixed  SCALE with the dyadic pilot held fixed at all higher orders;
  seed_refit, seed_fixed  the same for seed-only sampling.
The original evaluation (10^6 draws per order shared by all methods) gives first_rrmse* and the position and
degree-parameter errors. The reported rrmse* use numerators from a common importance-sampling mixture with the
original denominators: the defensive mixture of experiments/degree/supplementary.py for the regular setting and
the tilted mixture of tilt.py for the weak setting.

Times: `seconds` and `first_seconds` both hold this run's fitting clock. In results/pilots/records.csv.gz,
`first_seconds` is the clock of the reported run and `seconds` (used in the table) is a re-timing of the same
four fits of every graph on one host, which reproduced each fit's objective and iteration count exactly.
Writes one row per graph and method (default results/pilots/records.csv.gz; rows of the other setting are kept).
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "degree"))

from threadpoolctl import threadpool_limits  # noqa: E402

from scale.evaluate import evaluate  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402
from scale.likelihood import INNER  # noqa: E402
from supplementary import mixture_numerators, pooled  # noqa: E402
from tilt import tilted_numerators  # noqa: E402

ORDERS = tuple(range(2, 10))
SEED = 20261211
DYAD = dict(regular=12, weak=4)
METHODS = dict(scale_refit=dict(method="scale"), scale_fixed=dict(method="scale", update=False),
               seed_refit=dict(method="seed"), seed_fixed=dict(method="seed", update=False))
COLUMNS = (["experiment", "setting", "graph", "seed", "method", "rrmse"] + [f"rrmse{m}" for m in ORDERS]
           + ["first_rrmse"] + [f"first_rrmse{m}" for m in ORDERS]
           + ["position_rmse", "alpha_rmse", "seconds", "first_seconds", "iterations", "converged", "objective"])


def one_graph(setting, g):
    seed = SEED + g
    graph = generate(10_000, ORDERS, seed, degree_sd=.5, rank=2, dyad=DYAD[setting], target=INNER)
    fits, details = {}, {}
    for label in map(str, rng_for(seed, 51).permutation(tuple(METHODS))):
        fits[label], details[label], _, _ = fit(graph, seed, **METHODS[label], final_steps=520)
        print(f"{setting} graph {g} {label}: {details[label]['seconds']:.1f} s", flush=True)
    metrics = evaluate(graph, fits, seed, 1_000_000)
    first = next(iter(metrics.values()))["evaluation_by_order"]
    denominators = {m: first[str(m)]["denominator"]["total"] for m in ORDERS}
    numerators_at = mixture_numerators if setting == "regular" else tilted_numerators
    numerators = {m: numerators_at(graph, fits, seed, m) for m in ORDERS}
    rows = []
    for label in METHODS:
        e, opt = metrics[label], details[label]["optimizer"]
        num = {m: numerators[m][label] for m in ORDERS}
        row = dict(experiment="pilots", setting=setting, graph=g, seed=seed, method=label,
                   rrmse=repr(pooled(num, denominators)), first_rrmse=repr(e["rrmse"]),
                   position_rmse=repr(e["position_rmse"]), alpha_rmse=repr(e["alpha_rmse"]),
                   seconds=repr(details[label]["seconds"]), first_seconds=repr(details[label]["seconds"]),
                   iterations=opt["iterations"], converged=int(bool(opt["converged"])),
                   objective=repr(opt["objective"]))
        for m in ORDERS:
            row[f"rrmse{m}"] = repr(sqrt(num[m] / denominators[m]))
            row[f"first_rrmse{m}"] = repr(e["rrmse_by_order"][str(m)])
        rows.append(row)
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
    p.add_argument("--out", type=Path, default=ROOT / "results" / "pilots" / "records.csv.gz")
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
