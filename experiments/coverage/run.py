"""Coverage of one-step Wald intervals (coverage section of the supplement).

    python experiments/coverage/run.py N GAMMA [--replications 1-500] [--out-dir DIR]

N is 2000 or 5000 and GAMMA (the budget ratio) is 4 or 16. Orders two through five, mean dyadic degree 12 and
mean hyperdegree 20 at higher orders, degree parameters with standard deviation 0.5, rank two. The latent
positions and intercepts are fixed across replications (seed 20261211 + 300000 + N); replication r redraws the
hypergraph with seed 20261211 + r. Before any hypergraph is drawn, ten target vertices (spread over expected
degree) and ten target hyperedges per order (at probability quantiles 5% to 99.9% among 10^6 uniform candidates)
are chosen from the truth alone. Each replication fits SCALE (final fit capped at 520 iterations), takes one
Newton step from the retained possible hyperedges, and forms 95% Wald intervals for the degree parameter and the
two aligned position coordinates of each target vertex and for the probability of each target hyperedge.

Writes replications.csv.gz (one row per replication) and intervals.csv.gz (one row per replication and
parameter, with coverage indicators and lengths for the ten targets) into DIR (default results/coverage/);
rows of other cells already in those files are kept.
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

from scale.evaluate import coverage, select_coverage_targets  # noqa: E402
from scale.fit import fit  # noqa: E402
from scale.generate import Graph, bernoulli_layer, generate, rng_for, theta_for  # noqa: E402
from scale.likelihood import INNER, one_step  # noqa: E402

ORDERS = (2, 3, 4, 5)
SEED = 20261211
STEPS = 520
REPLICATION_COLUMNS = ["experiment", "n", "gamma", "replication", "seed", "truth_seed", "observed_edges",
                       "seconds", "iterations", "converged", "singular_vertices"]
INTERVAL_COLUMNS = (["n", "gamma", "replication", "parameter"] + [f"covered{i}" for i in range(1, 11)]
                    + [f"length{i}" for i in range(1, 11)])


def targets(n, truth_seed):
    """Target vertices and hyperedges, chosen from the fixed truth and its calibrated intercepts."""
    truth = theta_for(n, 2, .5, truth_seed, INNER)
    expected = {m: n * (12 if m == 2 else 20) / m for m in ORDERS}
    beta = {m: bernoulli_layer(truth, m, expected[m], None, rng_for(truth_seed, 11, m), INNER, beta_only=True)
            for m in ORDERS}
    empty = Graph(truth, beta, expected, dict.fromkeys(ORDERS), {}, INNER, None, None)
    return select_coverage_targets(empty, truth_seed, count=1_000_000)


def one_replication(n, gamma, r, vertices, members):
    seed, truth_seed = SEED + r, SEED + 300_000 + n
    graph = generate(n, ORDERS, seed, rank=2, degree_sd=.5, dyad=12, target=INNER, fixed_truth_seed=truth_seed)
    point, details, _, (layers, _, _) = fit(graph, seed, method="scale", gamma=gamma, steps=STEPS,
                                            final_steps=STEPS, return_layers=True)
    updated, covariance = one_step(point, layers)
    c = coverage(graph, updated, covariance, vertices, members)
    opt = details["optimizer"]
    replication = dict(experiment="coverage", n=n, gamma=gamma, replication=r, seed=seed, truth_seed=truth_seed,
                       observed_edges=sum(map(len, graph.observed.values())), seconds=repr(details["seconds"]),
                       iterations=opt["iterations"], converged=int(bool(opt["converged"])),
                       singular_vertices=len(c["information_issues"].get("singular_information", [])))
    blocks = [(name, c["theta_covered"][:, j], c["theta_length"][:, j]) for j, name in enumerate(("alpha", "z1", "z2"))]
    blocks += [(f"p{m}", e["covered"], e["length"]) for m, e in sorted(c["edges"].items())]
    intervals = []
    for name, covered, length in blocks:
        row = dict(n=n, gamma=gamma, replication=r, parameter=name)
        row.update({f"covered{i}": int(v) for i, v in enumerate(covered, 1)})
        row.update({f"length{i}": repr(float(v)) for i, v in enumerate(length, 1)})
        intervals.append(row)
    print(f"n {n} gamma {gamma} replication {r}: {details['seconds']:.1f} s", flush=True)
    return replication, intervals


def read(path, n, gamma):
    if not path.exists():
        return []
    with gzip.open(path, "rt", newline="") as f:
        return [row for row in csv.DictReader(f) if (int(row["n"]), int(row["gamma"])) != (n, gamma)]


def write(path, columns, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(text.getvalue().encode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=(2000, 5000))
    p.add_argument("gamma", type=int, choices=(4, 16))
    p.add_argument("--replications", default="1-500", help="for example 1-500 or 3")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "coverage")
    a = p.parse_args()
    first, _, last = a.replications.partition("-")
    rep_path, int_path = a.out_dir / "replications.csv.gz", a.out_dir / "intervals.csv.gz"
    replications, intervals = read(rep_path, a.n, a.gamma), read(int_path, a.n, a.gamma)
    with threadpool_limits(limits=1):
        vertices, members = targets(a.n, SEED + 300_000 + a.n)
        for r in range(int(first), int(last or first) + 1):
            replication, rows = one_replication(a.n, a.gamma, r, vertices, members)
            replications.append(replication)
            intervals += rows
            write(rep_path, REPLICATION_COLUMNS, replications)
            write(int_path, INTERVAL_COLUMNS, intervals)


if __name__ == "__main__":
    main()
