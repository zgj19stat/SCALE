"""Run the design and optimizer in the order of the observed layers."""
from dataclasses import replace
from math import comb
from time import perf_counter

import numpy as np

from scale.sampling import UniformEdges
from scale.design import CINEProposal, CINESampler, ProductProposal, Thinning, interaction_scale, sample
from scale.directed import DirectedProposal, DirectedUniform
from scale.domain import full_layer
from scale.generate import rng_for
from scale.likelihood import INNER, TRIADIC, optimize, scores, spectral
from scale.weights import fit_weights


def sample_batches(edges, y, offset, weight):
    return lambda: ((edges, y, offset, weight),)


def key_order(key):
    return sum(key) if isinstance(key, tuple) else key


def fit(graph, seed, *, method="scale", gamma=4, gamma_dyad=None, steps=520, grid=None, count=144,
        update=True, apply_thinning=True, return_layers=False, stability=False, final_steps=None,
        checkpoint_report=None, balance_intercepts=False, ridge=0.):
    started = perf_counter()
    directed = isinstance(next(iter(graph.observed)), tuple)
    n, rank = len(graph.truth) // (2 if directed else 1), graph.truth.shape[1] - 1
    keys = sorted(graph.observed, key=lambda key: (key_order(key), key))
    base = keys[0]
    n_parameters = len(graph.truth)
    initial = spectral(n_parameters, graph.observed[base], rank, rng_for(seed, 20))
    observed = {key: len(graph.observed[key]) for key in keys}
    layers, stats, pilot_log = {}, {}, []
    target = graph.target
    final_steps = steps if final_steps is None else final_steps
    if final_steps < 1:
        raise ValueError("The final iteration cap must be positive")
    if stability and (directed or graph.weights is not None or target != INNER):
        raise ValueError("Stability checkpoints require the J/CP model")

    def train(start, layers, *, fit_target, max_steps, beta=None, checkpoint=None):
        return optimize(start, layers, observed, graph.expected, previous=beta,
                        steps=max_steps, target=fit_target, directed=directed, checkpoint=checkpoint,
                        balance_intercepts=balance_intercepts, ridge=ridge)

    def uniform(key):
        return DirectedUniform(n, *key) if directed else UniformEdges(n, key)

    def select(key, pilot):
        if method.startswith("uniform") or key == base:
            return uniform(key)
        if method == "cine":
            return CINEProposal(pilot.theta[:, 0], pilot.theta[:, 1:], key)
        if method == "cine_refit":
            return CINESampler(pilot.theta[:, 0], pilot.theta[:, 1:], key)
        if method == "cine_refit_cm":
            return CINESampler(pilot.theta[:, 0], pilot.theta[:, 1:], key, coefficient=interaction_scale(key, 2))
        if directed:
            return DirectedProposal(pilot.theta[:n, 0], pilot.theta[n:, 0],
                                    pilot.theta[:n, 1:], pilot.theta[n:, 1:], *key,
                                    rng_for(seed, 21, *key))
        return ProductProposal(pilot.theta[:, 0], pilot.theta[:, 1:], key, rng_for(seed, 21, key),
                               h=key - 1 if method == "seed" else key, count=count, grid=grid)

    def retain(key, working, target_pilot):
        start = perf_counter()
        proposal = select(key, working)
        build_seconds = perf_counter() - start
        keys_rng = key if directed else (key,)
        budget_multiplier = gamma_dyad if key == base and gamma_dyad is not None else gamma
        B_m = budget_multiplier * graph.expected[key]
        thinning = None
        if key != base and method == "scale" and apply_thinning and target != INNER:
            from scale.likelihood import HYPERBOLIC
            from scipy.special import log_expit

            def difference(edges):
                if target == HYPERBOLIC:
                    target_score = scores(target_pilot.theta, edges, target)
                    log_p = log_expit(target_score) + log_expit(target_pilot.beta[base])
                    target_log_odds = log_p - np.log1p(-np.exp(log_p))
                else:
                    target_log_odds = scores(target_pilot.theta, edges, target)
                return target_log_odds - scores(working.theta, edges, INNER)

            thinning = Thinning(proposal, difference, B_m, rng_for(seed, 22, *keys_rng))
        edges, y, offset, weight, receipt = sample(proposal, graph.observed[key], B_m,
                                                   rng_for(seed, 23, *keys_rng), thinning=thinning,
                                                   inverse_weight=method == "uniform_ipw")
        stats[key] = dict(receipt, build_seconds=build_seconds)
        layers[key] = sample_batches(edges, y, offset, weight)

    if method == "full":
        if directed:
            raise ValueError("The registered design uses no full directed fits")
        layers = {m: full_layer(n, m, graph.observed[m]) for m in keys}
        stats = {m: dict(positive=observed[m], retained=comb(n, m)) for m in keys}
    else:
        retain(base, None, None)
    dyadic = {base: layers[base]}
    working = train(initial, dyadic, fit_target=INNER, max_steps=steps)
    target_pilot = working if target in (INNER, TRIADIC) else train(
        initial, dyadic, fit_target=target, max_steps=steps)
    pilot_log.append(dict(order=key_order(base), working=working.optimizer, target=target_pilot.optimizer))
    first_pilot = target_pilot
    order_previous = 2
    if method != "full":
        for key in keys[1:]:
            m = key_order(key)
            if m > order_previous and m >= 4 and update and method in ("scale", "seed", "cine_refit", "cine_refit_cm"):
                working = train(working.theta, layers, fit_target=INNER, max_steps=30, beta=working.beta)
                target_pilot = working if target == INNER else train(
                    target_pilot.theta, layers, fit_target=target, max_steps=30, beta=target_pilot.beta)
                pilot_log.append(dict(order=m, working=working.optimizer, target=target_pilot.optimizer))
            retain(key, working, target_pilot)
            order_previous = m
    snapshots, checkpoint_times = {}, {}
    report_seconds = 0.

    def save(cap, estimate):
        nonlocal report_seconds
        now = perf_counter()
        elapsed = estimate.optimizer.setdefault("elapsed_seconds", now - final_started - report_seconds)
        checkpoint_times[cap] = final_started + elapsed
        snapshots[cap] = estimate
        if checkpoint_report is not None:
            metrics = {k: estimate.optimizer[k] for k in (
                "iterations", "evaluations", "objective", "projected_gradient_inf", "elapsed_seconds",
                "converged")}
            checkpoint_report(cap, checkpoint_times[cap] - started, metrics)
            report_seconds += perf_counter() - now

    final_started = perf_counter()
    result = train(target_pilot.theta, layers, fit_target=target, max_steps=final_steps, beta=target_pilot.beta,
                   checkpoint=save if stability else None)
    optimization_seconds = perf_counter() - final_started
    weight_fit = None
    if graph.weights is not None:
        weight_fit = fit_weights(n, graph.observed, graph.weights)
    duration = perf_counter() - started
    if stability:
        # Pilot timing stops at the first cap or an earlier optimizer return.
        # Subsequent work is excluded from the benchmark and retained separately.
        optimization_seconds = checkpoint_times[final_steps] - final_started
        stability_seconds = duration - (checkpoint_times[final_steps] - started)
        duration = checkpoint_times[final_steps] - started
        result = replace(result, stability=snapshots)
    if not np.all(np.isfinite(result.theta)) or any(not np.isfinite(value) for value in result.beta.values()):
        raise ArithmeticError("Nonfinite fitted parameters")
    if any(stats[m]["positive"] != observed[m] for m in keys):
        raise AssertionError("Fit changed the observed positive set")
    details = dict(seconds=duration, final_optimization_seconds=optimization_seconds, optimizer=result.optimizer,
                   counts={str(key): value for key, value in stats.items()}, pilots=pilot_log)
    if stability:
        details.update(stability_seconds=stability_seconds,
                       checkpoint_report_seconds=report_seconds,
                       checkpoint_seconds={str(k): t - started for k, t in checkpoint_times.items()})
    return result, details, weight_fit, (layers, initial, first_pilot) if return_layers else None
