"""Check the directed inverse-probability fit described in Supplement C."""
from math import comb
import csv
import sys
import numpy as np
from experiments.targets.run import DIRECTED_ORDERS, N, RIDGE, SAMPLES, SEED, TARGETS
from scale.directed import DirectedUniform
from scale.fit import fit
from scale.generate import generate
from scale.likelihood import layer_loss


def diagnostic():
    seed = SEED + 1
    graph = generate(N, DIRECTED_ORDERS, seed, degree_sd=.5, dyad=12, rank=2,
                     target=TARGETS['directed'], directed=True, calibration_count=SAMPLES)
    est, _, _, (layers, _, _) = fit(graph, seed, method='uniform_ipw', balance_intercepts=True,
                                    ridge=RIDGE, final_steps=520, return_layers=True)
    key = (3, 3)
    edges, y, offset, weights = next(iter(layers[key]()))
    size = comb(N, 3) * comb(N-3, 3)
    inverse = 1 / (-np.expm1(-4 * graph.expected[key] / size))
    np.testing.assert_allclose(weights, np.where(y, 1., inverse), rtol=2.e-13)
    assert not offset.any()
    p = est.predict(key, edges)
    direct = -np.log(p[y]).sum() - inverse * np.log1p(-p[~y]).sum()
    objective = layer_loss(est.theta, est.beta[key], edges, y, offset, weights,
                           graph.target, np.zeros_like(est.theta))[0]
    np.testing.assert_allclose(direct, objective, rtol=1e-8)
    fresh = DirectedUniform(N, *key).draw(np.random.default_rng(1217), 100000)
    return dict(graph=1, tail=3, head=3, inverse=inverse, sampled_absent=p[~y].mean(),
                fresh_uniform=est.predict(key, fresh).mean(), draws=len(fresh))


if __name__ == '__main__':
    row = diagnostic()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
    writer.writeheader()
    writer.writerow(row)
