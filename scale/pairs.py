"""Order-by-order sampling that keeps every pair of vertices.

Order two enters every pilot and the final fit through its sum over all pairs, as in SCALE. The higher orders are sampled
with the designs, random streams and budgets of scale/fit.py, and the optimizer is that of SCALE."""
from math import comb, log
from time import perf_counter

from scale.design import ProductProposal, sample
from scale.direct import fit
from scale.fit import PILOT_STEPS
from scale.generate import rng_for
from scale.likelihood import spectral


def fit_pairs(graph, seed, loss, gamma, *, steps=520, count=144):
    """loss is the kernel of the sampled orders (scale/kernels.py). Returns theta, the intercepts and the details of the fit."""
    started = perf_counter()
    n, r = graph.truth.shape[0], graph.truth.shape[1] - 1
    pairs, sampled, intercepts = {2: graph.observed[2]}, {}, {}

    def refit(theta, steps):
        later = (steps,) if steps < 100 else (40, 80, 150, 250)
        theta, beta, info = fit(pairs, n, theta, sampled=sampled, loss=loss, beta0=intercepts, early=(), later=later,
                                steps=steps)
        intercepts.update({m: beta[m] for m in sampled})
        return theta, beta, info

    theta, _, _ = fit(pairs, n, spectral(n, graph.observed[2], r, rng_for(seed, 20)), steps=min(PILOT_STEPS, steps))
    for m in sorted(graph.observed)[1:]:
        if m >= 4:
            theta, _, _ = refit(theta, 30)
        proposal = ProductProposal(theta[:, 0], theta[:, 1:], m, rng_for(seed, 21, m), h=m, count=count)
        edges, y, offset, _, _ = sample(proposal, graph.observed[m], gamma * graph.expected[m], rng_for(seed, 23, m))
        sampled[m] = edges, y, offset
        rate = (len(graph.observed[m]) + .5) / (comb(n, m) + 1)
        intercepts[m] = log(rate / (1 - rate))
    theta, beta, info = refit(theta, steps)
    info["seconds"] = perf_counter() - started
    return theta, beta, info
