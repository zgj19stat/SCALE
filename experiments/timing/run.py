"""Timing study: fitting time of SCALE, uniform sampling with offsets, CINE and the full likelihood.

Panel A uses orders two through five and n = 32, ..., 100,000; panel B uses n = 500 and orders two through M,
M = 3, ..., 9. Each configuration has two batches of five graphs: the first batch (graphs 6-10) and the second
batch (graphs 1-5), with seed 20261211 + graph. Up to four single-thread fits run at a time, the method order
is randomized within each graph, and each fit stops at two hours of wall time or 10 GiB of resident memory.
Once a CINE or full-likelihood fit reaches a limit at some configuration of a panel, in either batch, the method
is not started at larger configurations of that panel. Run the first batch before the second.

    python experiments/timing/run.py first
    python experiments/timing/run.py second [--configs A32 B3] [--workers 4] [--out FILE]

Writes one row per graph and method to results/timing/records.csv.gz (or --out).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from threadpoolctl import threadpool_limits  # noqa: E402

from limits import LimitReached, limits  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402

SEED = 20261211
GRAPHS = {"first": range(6, 11), "second": range(1, 6)}
CONFIGS = ([(f"A{n}", n, 5) for n in (32, 64, 128, 256, 512, 1024, 2048, 4096, 10000, 30000, 100000)]
           + [(f"B{m}", 500, m) for m in range(3, 10)])
METHODS = ("scale", "cine", "uniform", "full")
STOPPABLE = ("cine", "full")
TIME_LIMIT, MEMORY_GIB = 7200, 10
FIELDS = ("batch", "config", "n", "highest", "graph", "seed", "method", "status", "seconds",
          "converged", "iteration_limit", "iterations", "objective")


def warm_up():
    """Compile the numerical kernels outside the measured fits."""
    with threadpool_limits(limits=1):
        graph = generate(18, (2, 3, 4), SEED)
        for method in ("scale", "uniform_ipw", "cine", "full"):
            fit(graph, SEED, method=method, steps=2)


def run_graph(batch, config, n, highest, g, stopped):
    seed = SEED + g
    with threadpool_limits(limits=1):
        graph = generate(n, tuple(range(2, highest + 1)), seed)
        rows = []
        for method in map(str, rng_for(seed, 51).permutation(METHODS)):
            row = dict(batch=batch, config=config, n=n, highest=highest, graph=g, seed=seed, method=method)
            if method in stopped:
                rows.append(dict(row, status="not_started"))
                continue
            started = perf_counter()
            try:
                with limits(TIME_LIMIT, MEMORY_GIB):
                    _, details, _, _ = fit(graph, seed, method=method)
            except LimitReached as reason:
                rows.append(dict(row, status=str(reason), seconds=perf_counter() - started))
                continue
            opt = details["optimizer"]
            rows.append(dict(row, status="returned", seconds=details["seconds"], converged=opt["converged"],
                             iteration_limit="ITERATIONS REACHED LIMIT" in opt["message"].upper(),
                             iterations=opt["iterations"], objective=opt["objective"]))
    return rows


def text(value):
    if value is None:
        return ""
    return str(int(value)) if isinstance(value, bool) else repr(value) if isinstance(value, float) else str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch", choices=("first", "second"))
    parser.add_argument("--configs", nargs="*", help="subset of configurations, e.g. A32 B3 (default: all)")
    parser.add_argument("--graphs", nargs="*", type=int, help="subset of the batch's graph numbers")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "timing" / "records.csv.gz")
    args = parser.parse_args()

    # Methods stopped by a limit in either batch, by panel: the configuration where the limit was reached.
    reached = {}
    if args.out.exists():
        with gzip.open(args.out, "rt") as stream:
            for r in csv.DictReader(stream):
                if r["status"] in ("time_limit", "memory_limit") and r["method"] in STOPPABLE:
                    index = [c[0] for c in CONFIGS].index(r["config"])
                    key = (r["config"][0], r["method"])
                    reached[key] = min(reached.get(key, index), index)
    new = not args.out.exists()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=warm_up) as pool:
        for index, (config, n, highest) in enumerate(CONFIGS):
            if args.configs and config not in args.configs:
                continue
            stopped = {m for m in STOPPABLE if reached.get((config[0], m), index) < index}
            graphs = [g for g in GRAPHS[args.batch] if not args.graphs or g in args.graphs]
            jobs = [pool.submit(run_graph, args.batch, config, n, highest, g, stopped) for g in graphs]
            rows = sorted((row for job in jobs for row in job.result()), key=lambda r: (r["graph"], r["method"]))
            for row in rows:
                if row["status"] in ("time_limit", "memory_limit") and row["method"] in STOPPABLE:
                    reached.setdefault((config[0], row["method"]), index)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(args.out, "at", newline="") as stream:
                writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
                if new:
                    writer.writeheader()
                    new = False
                writer.writerows({k: text(row.get(k)) for k in FIELDS} for row in rows)
            for row in rows:
                print(config, row["graph"], row["method"], row["status"], text(row.get("seconds")), flush=True)


if __name__ == "__main__":
    main()
