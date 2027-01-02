"""Order-by-order sampling and the other fits that SCALE is compared with (Supplement C).

For order-by-order sampling, `fit` starts from a pilot fitted to the pairs of vertices, samples the higher orders one after
another from working inner-product models fitted to the orders already sampled, and maximizes the likelihood of the retained
hyperedges. Uniform sampling needs no pilot. Its fit starts from the spectral value, or for the hyperbolic and triadic models
from the fit to the pairs, which takes a small part of the time.
"""
from math import comb
from time import perf_counter

import numpy as np
from scipy.special import log_expit

from scale.design import CINEProposal, CINESampler, ProductProposal, Thinning, interaction_scale, sample
from scale.directed import DirectedProposal, DirectedUniform
from scale.domain import full_layer
from scale.generate import rng_for
from scale.likelihood import HYPERBOLIC, INNER, TRIADIC, layer_loss, optimize, scores, spectral
from scale.sampling import UniformEdges
from scale.weights import fit_weights

PILOT_STEPS = 50  # iterations of the first pilot of order-by-order sampling; more change the time but not the errors
METHODS = ("orderwise", "seed", "uniform", "ipw", "cine", "cine_refit", "cine_refit_cm", "full")


def sample_batches(edges, y, offset, weight):
    return lambda: ((edges, y, offset, weight),)


def key_order(key):
    return sum(key) if isinstance(key, tuple) else key


def fit(graph, seed, *, method="orderwise", gamma=4, gamma_dyad=None, steps=520, final_steps=None,
        pilot_steps=None, update=True, apply_thinning=True, balance_vertices=True, balance_intercepts=False, ridge=0.,
        count=144, grid=None, loss=layer_loss, return_layers=False):
    """Fit `graph` with one of METHODS. Returns the estimate, a dictionary of details, the fit of the weights if the
    graph has weights, and (layers, starting value, first pilot) if `return_layers`.

    orderwise      order-by-order sampling, with thinning when the model has no product form (`apply_thinning`)
    seed           order-by-order sampling with subsets of m - 1 vertices from the proposal and one uniform vertex
    uniform, ipw   uniform sampling of every order with offsets, or with inverse probability weights
    cine           the design of CINE with seeds of m - 1 vertices enumerated from the pilot of the pairs
    cine_refit     the same design with pilots refitted before each order m >= 4; cine_refit_cm replaces the
                   coefficient of its seed weight by c_m
    full           the likelihood of all possible hyperedges

    gamma, gamma_dyad  budget ratio, and that of the lowest order if different
    steps, final_steps iteration limit of the fits, and that of the final fit if different
    pilot_steps        iteration limit of the first pilot, by default PILOT_STEPS for order-by-order sampling and seed
                       completion of models with a product form and `steps` otherwise (pilots of orders m >= 4 use 30)
    update             refit the working model before each order m >= 4
    balance_vertices, balance_intercepts, ridge, loss    see scale.likelihood.optimize
    count, grid        number of random directions for rank three and above, and of quadrature nodes per coordinate
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    started = perf_counter()
    directed = isinstance(next(iter(graph.observed)), tuple)
    n, rank = len(graph.truth) // (2 if directed else 1), graph.truth.shape[1] - 1
    keys = sorted(graph.observed, key=lambda key: (key_order(key), key))
    base, target = keys[0], graph.target
    initial = spectral(len(graph.truth), graph.observed[base], rank, rng_for(seed, 20))
    observed = {key: len(graph.observed[key]) for key in keys}
    layers, stats, pilot_log = {}, {}, []
    final_steps = steps if final_steps is None else final_steps
    if pilot_steps is None:
        short = method in ("orderwise", "seed") and target not in (HYPERBOLIC, TRIADIC)
        pilot_steps = min(PILOT_STEPS, steps) if short else steps
    if final_steps < 1:
        raise ValueError("The final iteration limit must be positive")

    def train(start, layers, *, fit_target, max_steps, beta=None):
        return optimize(start, layers, observed, graph.expected, previous=beta, steps=max_steps, target=fit_target,
                        directed=directed, balance_vertices=balance_vertices, balance_intercepts=balance_intercepts,
                        ridge=ridge, loss=loss)

    def select(key, pilot):
        if method in ("uniform", "ipw") or key == base:
            return DirectedUniform(n, *key) if directed else UniformEdges(n, key)
        alpha, z = pilot.theta[:, 0], pilot.theta[:, 1:]
        if method == "cine":
            return CINEProposal(alpha, z, key)
        if method == "cine_refit":
            return CINESampler(alpha, z, key)
        if method == "cine_refit_cm":
            return CINESampler(alpha, z, key, coefficient=interaction_scale(key, 2))
        if directed:
            return DirectedProposal(alpha[:n], alpha[n:], z[:n], z[n:], *key, rng_for(seed, 21, *key))
        return ProductProposal(alpha, z, key, rng_for(seed, 21, key), h=key - 1 if method == "seed" else key,
                               count=count, grid=grid)

    def retain(key, working, target_pilot):
        start = perf_counter()
        proposal = select(key, working)
        build_seconds = perf_counter() - start
        keys_rng = key if directed else (key,)
        budget = (gamma_dyad if key == base and gamma_dyad is not None else gamma) * graph.expected[key]
        thinning = None
        if key != base and method == "orderwise" and apply_thinning and target != INNER:

            def difference(edges):
                """Log odds under the pilot of the fitted model minus those under the working model."""
                if target == HYPERBOLIC:
                    log_p = log_expit(scores(target_pilot.theta, edges, target)) + log_expit(target_pilot.beta[base])
                    log_odds = log_p - np.log1p(-np.exp(log_p))
                else:
                    log_odds = scores(target_pilot.theta, edges, target)
                return log_odds - scores(working.theta, edges, INNER)

            thinning = Thinning(proposal, difference, budget, rng_for(seed, 22, *keys_rng))
        edges, y, offset, weight, receipt = sample(proposal, graph.observed[key], budget, rng_for(seed, 23, *keys_rng),
                                                   thinning=thinning, inverse_weight=method == "ipw")
        stats[key] = dict(receipt, build_seconds=build_seconds)
        layers[key] = sample_batches(edges, y, offset, weight)

    if method == "full":
        if directed:
            raise ValueError("The full likelihood is available for undirected hypergraphs only")
        layers = {m: full_layer(n, m, graph.observed[m]) for m in keys}
        stats = {m: dict(positive=observed[m], retained=comb(n, m)) for m in keys}
    else:
        retain(base, None, None)
    guided = method not in ("uniform", "ipw") or target in (HYPERBOLIC, TRIADIC)
    working, target_pilot, previous = None, None, 2
    if guided:
        pairs = {base: layers[base]}
        working = train(initial, pairs, fit_target=INNER, max_steps=pilot_steps)
        target_pilot = working if target in (INNER, TRIADIC) else train(initial, pairs, fit_target=target,
                                                                        max_steps=pilot_steps)
        pilot_log.append(dict(order=key_order(base), working=working.optimizer, target=target_pilot.optimizer))
    first_pilot = target_pilot
    for key in keys[1:] if method != "full" else ():
        m = key_order(key)
        if m > previous and m >= 4 and update and method in ("orderwise", "seed", "cine_refit", "cine_refit_cm"):
            working = train(working.theta, layers, fit_target=INNER, max_steps=30, beta=working.beta)
            target_pilot = working if target == INNER else train(target_pilot.theta, layers, fit_target=target,
                                                                 max_steps=30, beta=target_pilot.beta)
            pilot_log.append(dict(order=m, working=working.optimizer, target=target_pilot.optimizer))
        retain(key, working, target_pilot)
        previous = m

    final_started = perf_counter()
    start, beta = (target_pilot.theta, target_pilot.beta) if guided else (initial, None)
    result = train(start, layers, fit_target=target, max_steps=final_steps, beta=beta)
    final_seconds = perf_counter() - final_started
    weight_fit = None if graph.weights is None else fit_weights(n, graph.observed, graph.weights)
    seconds = perf_counter() - started
    if not np.all(np.isfinite(result.theta)) or any(not np.isfinite(value) for value in result.beta.values()):
        raise ArithmeticError("Nonfinite fitted parameters")
    if any(stats[m]["positive"] != observed[m] for m in keys):
        raise AssertionError("The fit did not retain every present hyperedge")
    details = dict(seconds=seconds, final_optimization_seconds=final_seconds, optimizer=result.optimizer,
                   counts={str(key): value for key, value in stats.items()}, pilots=pilot_log)
    return result, details, weight_fit, (layers, initial, first_pilot) if return_layers else None
