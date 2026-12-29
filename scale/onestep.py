"""Spectral initial values and matched one-step comparisons."""
from math import comb, log, sqrt
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import logit

from scale.generate import rng_for
from scale.likelihood import Estimate, INNER, one_step


def spectral_logit(n, edges, rank, rng):
    """Threshold adjacency singular values, then decompose its clipped logit."""
    i, j = edges.T
    a = coo_matrix((np.ones(len(edges)), (i, j)), (n, n)).tocsr()
    a = a + a.T
    density = len(edges) / comb(n, 2)
    cutoff = 2 * sqrt(n * density * (1 - density))
    k = min(n - 1, max(12, 3 * rank))
    start = rng.normal(size=n)
    while True:
        eigenvalues, vectors = eigsh(a.astype(float), k=k, which="LM", v0=start, tol=1e-10)
        retain = abs(eigenvalues) >= cutoff
        if not np.all(retain) or k == n - 1:
            break
        k = min(n - 1, 2 * k)
    thresholded = (vectors[:, retain] * eigenvalues[retain]) @ vectors[:, retain].T
    np.clip(thresholded, .1 * density, 1 - .1 * density, out=thresholded)
    log_odds = logit(thresholded)
    del thresholded
    row_mean = log_odds.mean(axis=1)
    grand_mean = row_mean.mean()
    alpha = row_mean - grand_mean
    log_odds -= row_mean[:, None]
    log_odds -= row_mean[None, :]
    log_odds += grand_mean
    values, positions = eigsh(LinearOperator((n,n), matvec=lambda v: log_odds @ v),
                              k=rank, which="LA", v0=start, tol=1e-10)
    z = positions * np.sqrt(np.maximum(values, 0.) * sqrt(rank))
    z -= z.mean(axis=0)
    return np.column_stack((alpha, z)), float(grand_mean)


def comparisons(graph, seed, method, estimate, extra, fit_row):
    start = perf_counter()
    layers, _, pilot = extra
    n, rank = len(graph.truth), graph.truth.shape[1] - 1
    initial, dyad_intercept = spectral_logit(n, graph.observed[2], rank, rng_for(seed, 35))
    beta = {m: log((len(edges) + .5) / (comb(n, m) - len(edges) + .5))
            for m, edges in graph.observed.items()}
    beta[2] = dyad_intercept
    initial_fit = Estimate(initial, beta, {}, INNER)
    spectral_seconds = perf_counter() - start

    def update(name, method_estimate, elapsed):
        start_step = perf_counter()
        updated, covariance = one_step(method_estimate, layers)
        row = dict(status="returned", seconds=elapsed + perf_counter() - start_step,
                   finite_information=int(np.isfinite(covariance[:, 0, 0]).sum()),
                   information_issues=updated.information_issues)
        return name, updated, row

    if method == "full":
        items = [update("spectral_full_step", initial_fit, spectral_seconds)]
    else:
        design_seconds = fit_row["seconds"] - fit_row["final_optimization_seconds"]
        dyadic = Estimate(pilot.theta, beta | pilot.beta, pilot.optimizer)
        items = [("spectral", initial_fit, dict(status="returned", seconds=spectral_seconds)),
                 update("spectral_corrected_step", initial_fit, design_seconds + spectral_seconds),
                 update("dyadic_corrected_step", dyadic, design_seconds),
                 update("scale_step", estimate, fit_row["seconds"])]
    return ({name: result for name, result, _ in items}, {name: row for name, _, row in items})
