"""Paired comparison of SCALE and CINE on the same graphs.

n = 32, 64, 128, 256, 512 and 1,024 with orders two through five; graphs 1-100 per size with seed
20261211 + graph. Both methods are fitted to every graph in random order, one thread per fit (four fits ran at a
time), and evaluated on one common evaluation sample: exact enumeration for n <= 200, otherwise the union of
high-probability possible hyperedges of both fits summed exactly plus 1,000,000 draws per order from the proposal
at the true parameters (scale.evaluate with precision=True). The CINE design is scale.design.CINEProposal.

    python experiments/cine/run.py [--sizes 32 64] [--graphs 1-100] [--workers 4] [--out FILE]

Writes one row per graph and method to results/cine/records.csv.gz (or --out).

    python experiments/cine/run.py --methods scale cine_refit --out results/cine/refit.csv.gz

adds the version of CINE that refits its pilot before each order m >= 4, as SCALE does. Its seeds come from
scale.design.CINESampler, which has the law of the enumerated design, so only its errors are comparable.

    python experiments/cine/run.py --sizes 512 --methods scale cine_refit_cm --out results/cine/coefficient.csv.gz

replaces the pairwise coefficient of the CINE seed weight by c_m and leaves everything else unchanged.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import multiprocessing
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from threadpoolctl import threadpool_limits  # noqa: E402

from scale.evaluate import evaluate  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import generate, rng_for  # noqa: E402

SEED = 20261211
SIZES = (32, 64, 128, 256, 512, 1024)
ORDERS = (2, 3, 4, 5)
EVALUATION_DRAWS = 1_000_000
FIELDS = ("n", "graph", "seed", "method", "seconds", "converged", "iterations", "objective", "rrmse",
          "rrmse_2", "rrmse_3", "rrmse_4", "rrmse_5", "position_rmse", "alpha_rmse", "build_seconds", "retained",
          "suffix_multiplications", "evaluation_draws")


def warm_up():
    """Compile the numerical kernels outside the measured fits."""
    with threadpool_limits(limits=1):
        graph = generate(18, (2, 3, 4), SEED)
        for method in ("scale", "cine"):
            fit(graph, SEED, method=method, steps=2)


def run_graph(n, g, methods=("scale", "cine")):
    seed = SEED + g
    with threadpool_limits(limits=1):
        graph = generate(n, ORDERS, seed)
        estimates, rows = {}, {}
        for method in map(str, rng_for(seed, 51).permutation(methods)):
            estimates[method], details, _, _ = fit(graph, seed, method=method)
            opt, layers = details["optimizer"], details["counts"].values()
            rows[method] = dict(n=n, graph=g, seed=seed, method=method, seconds=details["seconds"],
                                converged=opt["converged"], iterations=opt["iterations"],
                                objective=opt["objective"],
                                build_seconds=sum(layer.get("build_seconds", 0.) for layer in layers),
                                retained=sum(layer["retained"] for layer in layers),
                                suffix_multiplications=sum(layer.get("suffix_multiplications", 0) for layer in layers),
                                evaluation_draws=EVALUATION_DRAWS)
        for method, result in evaluate(graph, estimates, seed, EVALUATION_DRAWS, precision=True).items():
            rows[method].update(rrmse=result["rrmse"], position_rmse=result["position_rmse"],
                                alpha_rmse=result["alpha_rmse"],
                                **{f"rrmse_{m}": v for m, v in result["rrmse_by_order"].items()})
    return [rows[method] for method in methods]


def text(value):
    if value is None:
        return ""
    return str(int(value)) if isinstance(value, bool) else repr(value) if isinstance(value, float) else str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", type=int, default=SIZES)
    parser.add_argument("--graphs", default="1-100", help="range of graph numbers, e.g. 1-100")
    parser.add_argument("--methods", nargs="*", default=("scale", "cine"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "cine" / "records.csv.gz")
    args = parser.parse_args()
    first, last = map(int, args.graphs.split("-")) if "-" in args.graphs else (int(args.graphs),) * 2
    new = not args.out.exists()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=warm_up) as pool:
        for n in args.sizes:
            jobs = [pool.submit(run_graph, n, g, tuple(args.methods)) for g in range(first, last + 1)]
            with gzip.open(args.out, "at", newline="") as stream:
                writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
                if new:
                    writer.writeheader()
                    new = False
                for job in jobs:
                    rows = job.result()
                    writer.writerows({k: text(row.get(k)) for k in FIELDS} for row in rows)
                    for row in rows:
                        print(n, row["graph"], row["method"], text(row["seconds"]), text(row["rrmse"]), flush=True)


if __name__ == "__main__":
    main()
