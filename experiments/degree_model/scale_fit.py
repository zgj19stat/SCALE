"""SCALE for the degree model. Without positions the Gaussian integral has a single node, so the sums over all possible
hyperedges are exact up to the end of the series."""
from math import comb, exp, log
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit(cache=True)
def leave_one_out(a, h):
    """e_h(a without i) for every i, by forward and backward tables."""
    n = len(a)
    back = np.zeros((n + 1, h + 1))
    back[:, 0] = 1.
    for i in range(n - 1, -1, -1):
        for j in range(1, h + 1):
            back[i, j] = back[i + 1, j] + a[i] * back[i + 1, j - 1]
    front = np.zeros(h + 1)
    front[0] = 1.
    out = np.zeros(n)
    for i in range(n):
        for j in range(h + 1):
            out[i] += front[j] * back[i + 1, h - j]
        for j in range(h, 0, -1):
            front[j] += a[i] * front[j - 1]
    return out


@njit(cache=True, fastmath=True)
def _pairs(x, degree, information):
    """Pairs with odds x_i x_j: sum of log(1 + odds), expected degrees and sums of p(1 - p)."""
    n = len(x)
    degree[:] = 0.
    information[:] = 0.
    total = 0.
    for i in range(n):
        a = x[i]
        s = t = l = 0.
        for j in range(i + 1, n):
            u = a * x[j]
            p = u / (1. + u)
            q = p / (1. + u)
            s += p
            t += q
            degree[j] += p
            information[j] += q
            l += np.log1p(u)
        degree[i] += s
        information[i] += t
        total += l
    return total


@njit(cache=True, fastmath=True)
def _pair_count(x):
    n = len(x)
    s = t = 0.
    for i in range(n):
        a = x[i]
        for j in range(i + 1, n):
            u = a * x[j]
            p = u / (1. + u)
            s += p
            t += p / (1. + u)
    return s, t


def order_sum(alpha, beta, m, count):
    """Intercept with expected number `count` of hyperedges, sum of log(1 + odds), expected degrees and information."""
    if m == 2:
        for _ in range(60):
            s, t = _pair_count(np.exp(alpha + beta / 2))
            step = max(-1., min(1., (s - count) / t))
            beta -= step
            if abs(step) < 1e-11:
                break
        degree, information = np.empty(len(alpha)), np.empty(len(alpha))
        total = _pairs(np.exp(alpha + beta / 2), degree, information)
        return beta, total, degree, information
    terms = []
    for q in range(1, 9):
        a = np.exp(q * alpha)
        terms.append(a * leave_one_out(a, m - 1))
        if exp(q * beta) * terms[-1].max() < 1e-13 * exp(beta) * terms[0].max():
            break
    sums = [t.sum() / m for t in terms]
    for _ in range(60):
        s = sum((-1)**q * exp((q + 1) * beta) * z for q, z in enumerate(sums))
        t = sum((-1)**q * (q + 1) * exp((q + 1) * beta) * z for q, z in enumerate(sums))
        step = max(-1., min(1., (s - count) / t))
        beta -= step
        if abs(step) < 1e-12:
            break
    weights = [(-1)**q * exp((q + 1) * beta) for q in range(len(terms))]
    return (beta, sum(w / (q + 1) * z for q, (w, z) in enumerate(zip(weights, sums))),
            sum(w * t for w, t in zip(weights, terms)), sum((q + 1) * w * t for q, (w, t) in enumerate(zip(weights, terms))))


def fit_scale(n, observed):
    """Maximum likelihood estimate. Returns the intercepts, the centered degree parameters, the information of the
    intercepts and of the vertices, the time, the iterations and the largest score in standard errors."""
    start = perf_counter()
    orders = sorted(observed)
    count = {m: len(observed[m]) for m in orders}
    present = sum(np.bincount(observed[m].ravel(), minlength=n) for m in orders).astype(float)
    if not present.all():
        raise ArithmeticError("A vertex belongs to no hyperedge")
    alpha = np.log(present)
    alpha -= alpha.mean()
    beta = {m: log(count[m] / comb(n, m)) for m in orders}

    def evaluate(alpha):
        value, degree, information, intercepts = -present @ alpha, 0., 0., []
        for m in orders:
            beta[m], total, d, i = order_sum(alpha, beta[m], m, count[m])
            value += total - count[m] * beta[m]
            degree = degree + d
            information = information + i
            intercepts.append(i.sum() / m)
        return value, degree - present, information, intercepts

    scale = 1 / np.sqrt(evaluate(alpha)[2])

    def objective(x):
        a = scale * x
        value, gradient, _, _ = evaluate(a - a.mean())
        return value, scale * (gradient - gradient.mean())

    result = minimize(objective, alpha / scale, jac=True, method="L-BFGS-B",
                      options=dict(maxiter=300, ftol=0., gtol=1e-7, maxcor=20))
    alpha = scale * result.x
    alpha -= alpha.mean()
    _, gradient, information, intercepts = evaluate(alpha)
    return (np.array([beta[m] for m in orders]), alpha, np.array(intercepts), information, perf_counter() - start,
            result.nit, float(np.abs(gradient / information).max()))
