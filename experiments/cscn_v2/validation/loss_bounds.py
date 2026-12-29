"""Bounds for coauthorship test loss in D.7. No penalty or sampling offsets."""
from math import ceil, exp
from unittest.mock import patch

import numpy as np
from numba import njit

from experiments.real_data.split import _mix
from scale import balanced, likelihood
from .split import METHODS, SEEDS


@njit(cache=True)
def grid(theta, m, intercept):
    """Sum the degree-m coefficients in (15), with the grid weight inside."""
    c = 1. / np.sqrt(m * (m - 1))
    z = theta[:, 1:] * np.sqrt(c)
    limit = int(np.ceil(np.max(np.abs(z)) * m)) + 5
    alpha = theta[:, 0] - 0.5 * (z*z).sum(1) + intercept / m
    coeff = np.empty(m + 1)
    total = 0.
    for j in range(-limit, limit + 1):
        for h in range(-limit, limit + 1):
            coeff[:] = 0.
            coeff[0] = 1.
            # Spread the common factor over m members to avoid large products.
            for i in range(len(alpha)):
                u = np.exp(alpha[i] + j*z[i, 0] + h*z[i, 1] - 0.5*(j*j+h*h)/m)
                for r in range(m, 0, -1):
                    coeff[r] += u * coeff[r-1]
            total += coeff[m]
    return total


def mass_bound(fit, m):
    """An upper bound on absent test loss via the odds of ALL possible teams."""
    if fit.theta.shape[1] != 3:
        raise ValueError("The two-dimensional bound requires degree plus two positions")
    lower = exp(-1/8) * sum(exp(-j*j/2) for j in range(-5, 6))
    mass = grid(fit.theta, m, fit.beta[m]) / lower**2
    if not np.isfinite(mass) or mass <= 0:
        raise ArithmeticError("Grid sum outside floating-point range")
    return mass * (1 + 1e-7)


@njit(cache=True)
def region(nodes, m, seed, scale, b_s, uniform, b_u):
    """Stream m-subsets, retaining the same 10% hash bucket as the outer split."""
    idx = np.arange(m)
    prefix = _mix(seed ^ _mix(np.uint64(m)))
    c = 1 / np.sqrt(m * (m-1))
    count = 0
    expected = np.zeros(2)
    negative = 0.
    if len(nodes) < m:
        return count, expected, negative
    while True:
        value = prefix
        for j in idx:
            value = _mix(value ^ (np.uint64(nodes[j]) + np.uint64(0x9E3779B97F4A7C15)))
        if (value >> np.uint64(11)) * (1./9007199254740992.) < 0.1:
            count += 1
            for r in range(2):
                w = scale if r == 0 else uniform
                eta = b_s if r == 0 else b_u
                x = y = 0.
                for j in idx:
                    i = nodes[j]
                    eta += w[i, 0] + c * (x*w[i, 1] + y*w[i, 2])
                    x += w[i, 1]
                    y += w[i, 2]
                expected[r] += 1./(1.+np.exp(-eta))
                if r == 1:
                    negative += max(eta, 0.) + np.log1p(np.exp(-abs(eta)))
        j = m - 1
        while j >= 0 and idx[j] == len(nodes) - m + j:
            j -= 1
        if j < 0:
            break
        idx[j] += 1
        for i in range(j+1, m):
            idx[i] = idx[i-1] + 1
    return count, expected, negative


def restart(train, layers, scale):
    """First split only. Refit Uniform from SCALE on Uniform's fixed sample."""
    solver = balanced.solve

    def tight(fun, x0, bounds, options, scales):
        return solver(fun, x0, bounds, dict(options, ftol=0.), scales)

    with patch.object(balanced, "solve", tight):
        result = likelihood.optimize(scale.theta.copy(), {k: layers[k] for k in train.keys},
                                     train.counts, train.counts, previous=scale.beta.copy(),
                                     steps=6000, balance_intercepts=True, ridge=1.)
    if result.optimizer["projected_gradient_inf"] > 3e-6:
        raise RuntimeError("Uniform restart failed to converge")
    return result


def bounds(train, test, fits, layers, seed):
    if train.directed or train.authors != tuple(sorted(train.authors)):
        raise ValueError("Expected the coauthor registry in identifier order")
    rank = np.lexsort((np.arange(train.n), -train.support()[0]))
    nodes = np.sort(rank[:30]).astype(np.int32)
    frequent = np.zeros(train.n, dtype=bool)
    frequent[rank[:ceil(.01 * train.n)]] = True
    s, u = (fits[k] for k in METHODS)
    extra = restart(train, layers["uniform"], s) if seed == SEEDS[0] else None
    rows = []
    for m in train.keys:
        row = dict(seed=seed, order=m, scale_upper=mass_bound(s, m))
        for name in METHODS:
            est = fits[name]
            eta = est.beta[m] + likelihood.scores(est.theta, test[m], likelihood.INNER)
            row[name + "_positive"] = np.logaddexp(0., -eta).sum()
        if m >= 5:
            # The negative contribution below is valid only when none is present.
            if np.isin(test[m], nodes).all(axis=1).any():
                raise ValueError("The reported region contains a positive test team")
            n, pred, neg = region(nodes, m, np.uint64(seed), s.theta, s.beta[m],
                                  u.theta, u.beta[m])
            row.update(possible=n, scale_expected=pred[0], uniform_expected=pred[1],
                       uniform_lower=neg)
            for name in METHODS:
                layer = layers[name][m]
                absent = layer.edges[~layer.y]
                row[name + "_absent"] = len(absent)
                row[name + "_frequent"] = int((frequent[absent].sum(axis=1) >= 2).sum())
            if extra is not None:
                row["restart_expected"] = region(nodes, m, np.uint64(seed), s.theta,
                                                  s.beta[m], extra.theta, extra.beta[m])[1][1]
        rows.append(row)
    return rows
