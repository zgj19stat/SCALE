"""Compiled loss of the hyperbolic model in Lorentz coordinates."""

from math import exp, log, log1p, sqrt
import numpy as np
from numba import njit


@njit(inline='always')
def _sig(x):
    if x >= 0.0:
        return 1.0 / (1.0 + exp(-x))
    t = exp(x)
    return t / (1.0 + t)


@njit(inline='always')
def _sp(x):
    return max(x, 0.0) + log1p(exp(-abs(x)))


@njit(inline='always')
def _terms(beta, multiplier, beta_tail, score, y, offset, weight):
    """Loss, score slope and intercept slope of one retained candidate."""
    # sigma(-score) is required even when sigma(score) rounds to 1.
    small = exp(-abs(score))
    inv = 1.0 / (1.0 + small)
    f = inv if score >= 0.0 else small * inv
    f_tail = small * inv if score >= 0.0 else inv
    p = multiplier * f
    if offset == 0.0:
        if y:
            return weight * (_sp(-beta) + _sp(-score)), -weight * f_tail, -weight * beta_tail
        r = (weight * p) / (1.0 - p)
        return -weight * log1p(-p), r * f_tail, r * beta_tail
    # The log expression avoids the ratio of potentially subnormal probabilities.
    eta = -_sp(-beta) - _sp(-score) - log1p(-p) + offset
    signed = -eta if y else eta
    residual = weight * (-_sig(signed) if y else _sig(signed)) / (1.0 - p)
    return weight * _sp(signed), residual * f_tail, residual * beta_tail


@njit(cache=True)
def hyper_loss(theta, beta, edges, y, offset, weight, grad):
    m = edges.shape[1]
    if m < 2 or theta.shape[1] != 3:
        raise ValueError('Expected two spatial coordinates and orders two and above')
    # Integer literals let the compiler specialize the short loops.
    if m == 2:
        return _order_loss(theta, beta, edges, y, offset, weight, grad, 2)
    if m == 3:
        return _order_loss(theta, beta, edges, y, offset, weight, grad, 3)
    if m == 4:
        return _order_loss(theta, beta, edges, y, offset, weight, grad, 4)
    if m == 5:
        return _order_loss(theta, beta, edges, y, offset, weight, grad, 5)
    raise ValueError('Orders above five are not supported')


@njit(cache=True)
def _order_loss(theta, beta, edges, y, offset, weight, grad, m):
    multiplier, beta_tail = _sig(beta), _sig(-beta)
    t = np.empty(len(theta))
    for i in range(len(t)):
        x, v = theta[i, 1], theta[i, 2]
        t[i] = sqrt(1.0 + x * x + v * v)
    distance = np.empty(m)
    slope = np.empty(m)
    inv_sinh = np.empty((m, m))
    loss = 0.0
    beta_grad = 0.0
    for row in range(len(edges)):
        w = 1.0 if weight is None else weight[row]
        if m == 2:
            a, b = edges[row, 0], edges[row, 1]
            d = max(t[a] * t[b] - theta[a, 1] * theta[b, 1] - theta[a, 2] * theta[b, 2], 1.0 + 1e-14)
            sinh = sqrt((d - 1.0) * (d + 1.0))
            dist = log(d + sinh) if d > 1.01 else log1p((d - 1.0) + sinh)
            score = theta[a, 0] + theta[b, 0] - dist
            ell, u, v = _terms(beta, multiplier, beta_tail, score, y[row], offset[row], w)
            loss += ell
            beta_grad += v
            grad[a, 0] += u
            grad[b, 0] += u
            term = 0.0 if d <= 1.0 + 1e-14 else -u / sinh
            for j in range(1, 3):
                xa, xb = theta[a, j], theta[b, j]
                grad[a, j] += term * (xa * t[b] / t[a] - xb)
                grad[b, j] += term * (xb * t[a] / t[b] - xa)
            continue
        score = 0.0
        for j in range(m):
            distance[j] = 0.0
            score += theta[edges[row, j], 0]
        for j in range(m - 1):
            a = edges[row, j]
            for k in range(j + 1, m):
                b = edges[row, k]
                d = max(t[a] * t[b] - theta[a, 1] * theta[b, 1] - theta[a, 2] * theta[b, 2], 1.0 + 1e-14)
                sinh = sqrt((d - 1.0) * (d + 1.0))
                r = log(d + sinh) if d > 1.01 else log1p((d - 1.0) + sinh)
                distance[j] += r
                distance[k] += r
                inv_sinh[j, k] = 0.0 if d <= 1.0 + 1e-14 else 1.0 / sinh
        min_d = distance[0]
        for j in range(1, m):
            min_d = min(min_d, distance[j])
        total = 0.0
        for j in range(m):
            z = min_d / distance[j]
            z2 = z * z
            z4 = z2 * z2
            z8 = z4 * z4
            slope[j] = z8 * z8 * z4
            total += slope[j]
        mean = min_d * (total / m) ** (-0.05)
        ell, u, v = _terms(beta, multiplier, beta_tail, score - mean, y[row], offset[row], w)
        loss += ell
        beta_grad += v
        for j in range(m):
            grad[edges[row, j], 0] += u
            slope[j] = mean * slope[j] / (total * distance[j])
        for j in range(m - 1):
            a = edges[row, j]
            for k in range(j + 1, m):
                b = edges[row, k]
                term = -u * (slope[j] + slope[k]) * inv_sinh[j, k]
                for l in range(1, 3):
                    xa, xb = theta[a, l], theta[b, l]
                    grad[a, l] += term * (xa * t[b] / t[a] - xb)
                    grad[b, l] += term * (xb * t[a] / t[b] - xa)
    return loss, beta_grad
