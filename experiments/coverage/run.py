"""Coverage of 95% Wald intervals centered at the SCALE fit.

    python -m experiments.coverage.run {2000,5000} [--graphs 1-500] [--out output]

Orders two through five with mean degree 12 at order two and 20 at each higher order. The true parameters are fixed for each
n (seed 20261211 + 300000 + n), and replication r draws the hypergraph with seed 20261211 + r. Ten target vertices, spread over
the expected degrees, and ten target hyperedges per order, at equally spaced percentiles (5% to 99.9%) of the true
probabilities of 10^6 uniform draws, are chosen from the true parameters alone. The covariance of a vertex is the inverse of
its full information at the fit (scale/information.py).

Writes OUT/coverage/replications.csv.gz, one row per replication, and OUT/coverage/intervals.csv.gz, one row per replication
and parameter with the coverage and the length of the intervals of the ten targets.
"""
from experiments.common import INNER, SEED, Estimate, fit_scale, generate, parser, rng_for, write
from time import perf_counter

import numpy as np

from scale.evaluate import coverage, select_coverage_targets
from scale.generate import Graph, bernoulli_layer, theta_for
from scale.information import full_information

ORDERS = (2, 3, 4, 5)


def truth_seed(n):
    return SEED + 300_000 + n


def targets(n):
    """Target vertices and hyperedges, chosen from the true parameters and their intercepts."""
    seed = truth_seed(n)
    truth = theta_for(n, 2, .5, seed, INNER)
    expected = {m: n * (12 if m == 2 else 20) / m for m in ORDERS}
    beta = {m: bernoulli_layer(truth, m, expected[m], None, rng_for(seed, 11, m), INNER, beta_only=True) for m in ORDERS}
    empty = Graph(truth, beta, expected, dict.fromkeys(ORDERS), {}, INNER, None, None)
    return select_coverage_targets(empty, seed, count=1_000_000)


def replication(n, r):
    """Hypergraph, SCALE fit, full information of every vertex, details and the time of the fit and the information."""
    seed = SEED + r
    graph = generate(n, ORDERS, seed, fixed_truth_seed=truth_seed(n))
    start = perf_counter()
    estimate, details = fit_scale(graph, seed)
    information = full_information(estimate.theta, estimate.beta)
    return graph, estimate, (information + information.transpose(0, 2, 1)) / 2, details, perf_counter() - start


def covariances(information):
    """Inverses of the information blocks, missing where a block is singular."""
    out = np.full_like(information, np.nan)
    regular = np.linalg.eigvalsh(information)[:, 0] > 1e-10
    out[regular] = np.linalg.inv(information[regular])
    return out, int((~regular).sum())


def main():
    p = parser(__doc__, graphs="1-500")
    p.add_argument("n", type=int)
    a = p.parse_args()
    vertices, members = targets(a.n)
    for r in a.graphs:
        graph, estimate, information, details, seconds = replication(a.n, r)
        covariance, singular = covariances(information)
        c = coverage(graph, Estimate(estimate.theta, estimate.beta, {}), covariance, vertices, members)
        lead = dict(n=a.n, replication=r)
        fits = [dict(lead, seed=SEED + r, seconds=details["seconds"], iterations=details["iterations"],
                     converged=int(details["converged"]), seconds_with_information=seconds, singular=singular)]
        blocks = [(name, c["theta_covered"][:, j], c["theta_length"][:, j]) for j, name in enumerate(("alpha", "z1", "z2"))]
        blocks += [(f"p{m}", e["covered"], e["length"]) for m, e in sorted(c["edges"].items())]
        intervals = [dict(lead, parameter=name, **{f"covered{i}": x for i, x in enumerate(covered, 1)},
                          **{f"length{i}": x for i, x in enumerate(length, 1)}) for name, covered, length in blocks]
        write(a.out / "coverage" / "replications.csv.gz", fits, ("n", "replication"))
        write(a.out / "coverage" / "intervals.csv.gz", intervals, ("n", "replication"))
        print(a.n, r, f"{details['seconds']:.2f} s, {seconds:.2f} s with the information", flush=True)


if __name__ == "__main__":
    main()
