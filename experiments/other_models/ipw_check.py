"""Inverse probability weighting on the first graph of the directed model, tails and heads of size three.

    python -m experiments.other_models.ipw_check [--out output]

Writes OUT/other_models/ipw_check.json with the weight of the sampled absent hyperedges, the mean fitted probability among
them and on 100,000 fresh uniform draws, and the mean true probability over all possible hyperedges.
"""
from experiments.common import OUTPUT, SEED, fit, generate
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from experiments.other_models.run import RIDGE, SIZES
from scale.directed import DirectedUniform

KEY = (3, 3)
FRESH = 100_000


def check(n=10_000, graph_number=1):
    seed = SEED + graph_number
    graph = generate(n, SIZES, seed, directed=True)
    estimate, details, _, (layers, _, _) = fit(graph, seed, method="ipw", gamma=4, ridge=RIDGE, return_layers=True)
    (edges, present, _, weight), = layers[KEY]()
    size = comb(n, 3) * comb(n - 3, 3)
    expected = 1 / -np.expm1(-4 * graph.expected[KEY] / size)
    np.testing.assert_allclose(weight, np.where(present, 1., expected), rtol=2e-13)
    fresh = DirectedUniform(n, *KEY).draw(np.random.default_rng(1217), FRESH)
    return dict(graph=graph_number, tail=KEY[0], head=KEY[1], weight=expected,
                mean_probability_sampled_absent=float(estimate.predict(KEY, edges)[~present].mean()),
                mean_probability_fresh=float(estimate.predict(KEY, fresh).mean()), fresh_draws=FRESH,
                mean_true_probability=graph.expected[KEY] / size, iterations=details["optimizer"]["iterations"],
                converged=details["optimizer"]["converged"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--vertices", type=int, default=10_000)
    a = p.parse_args()
    path = a.out / "other_models" / "ipw_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(check(a.vertices), indent=1) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
