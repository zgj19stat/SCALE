"""Compiled losses for hyperedges of orders two through ten, one loop per order.

`fast_loss` has the signature of `scale.likelihood.layer_loss` and returns the same loss and gradient. For the inner-product
and squared-distance models with rank two the two agree bit for bit. Only the speed differs: the sums over the members of a
hyperedge are unrolled. The inner-product model with rank four has a kernel too, and `fast_loss` calls `layer_loss` for all
other models."""
from math import sqrt

import numpy as np
from numba import njit

from scale.likelihood import DISTANCE, INNER, layer_loss

ORDERS = range(2, 11)


@njit(inline="always", fastmath=False)
def _accumulate(theta, i, state):
    a, sx, xx, sy, yy = state
    x = theta[i, 1]
    y = theta[i, 2]
    return a + theta[i, 0], sx + x, xx + x*x, sy + y, yy + y*y


@njit(inline="always", fastmath=False)
def _scatter(grad, theta, i, residual, c, sx, sy, times):
    # Multiply residual * (c * delta) in this order; forming residual * c first changes the last bits.
    grad[i, 0] += residual
    grad[i, 1] += residual * (c * (sx - times * theta[i, 1]))
    grad[i, 2] += residual * (c * (sy - times * theta[i, 2]))


def _two(m, distance, weighted):
    # The order m and the two switches are constants of each kernel, so the compiler removes the unused branches.
    times = m if distance else 1

    @njit(fastmath=False)
    def kernel(theta, beta, edges, y, offset, weight, grad):
        c = 1 / sqrt(2 * m * (m - 1) / 2)
        loss = 0.
        beta_grad = 0.
        for row in range(len(edges)):
            state = _accumulate(theta, edges[row, 0], (0., 0., 0., 0., 0.))
            state = _accumulate(theta, edges[row, 1], state)
            if m >= 3:
                state = _accumulate(theta, edges[row, 2], state)
            if m >= 4:
                state = _accumulate(theta, edges[row, 3], state)
            if m >= 5:
                state = _accumulate(theta, edges[row, 4], state)
            if m >= 6:
                state = _accumulate(theta, edges[row, 5], state)
            if m >= 7:
                state = _accumulate(theta, edges[row, 6], state)
            if m >= 8:
                state = _accumulate(theta, edges[row, 7], state)
            if m >= 9:
                state = _accumulate(theta, edges[row, 8], state)
            if m >= 10:
                state = _accumulate(theta, edges[row, 9], state)
            score, sx, xx, sy, yy = state
            score += .5 * c * (sx*sx - times * xx)
            score += .5 * c * (sy*sy - times * yy)
            eta = beta + score + offset[row]
            signed = -eta if y[row] else eta
            t = np.exp(-abs(signed))
            value = max(signed, 0.) + np.log1p(t)
            residual = 1. / (1. + t) if signed >= 0. else t / (1. + t)
            if y[row]:
                residual = -residual
            if weighted:
                value *= weight[row]
                residual *= weight[row]
            loss += value
            beta_grad += residual
            _scatter(grad, theta, edges[row, 0], residual, c, sx, sy, times)
            _scatter(grad, theta, edges[row, 1], residual, c, sx, sy, times)
            if m >= 3:
                _scatter(grad, theta, edges[row, 2], residual, c, sx, sy, times)
            if m >= 4:
                _scatter(grad, theta, edges[row, 3], residual, c, sx, sy, times)
            if m >= 5:
                _scatter(grad, theta, edges[row, 4], residual, c, sx, sy, times)
            if m >= 6:
                _scatter(grad, theta, edges[row, 5], residual, c, sx, sy, times)
            if m >= 7:
                _scatter(grad, theta, edges[row, 6], residual, c, sx, sy, times)
            if m >= 8:
                _scatter(grad, theta, edges[row, 7], residual, c, sx, sy, times)
            if m >= 9:
                _scatter(grad, theta, edges[row, 8], residual, c, sx, sy, times)
            if m >= 10:
                _scatter(grad, theta, edges[row, 9], residual, c, sx, sy, times)
        return loss, beta_grad
    return kernel


def _four(m):
    @njit(fastmath=False)
    def kernel(theta, beta, edges, y, offset, grad):
        c = 1 / sqrt(4 * m * (m - 1) / 2)
        loss = 0.
        beta_grad = 0.
        for row in range(len(edges)):
            a = s1 = s2 = s3 = s4 = q = 0.
            for k in range(m):
                i = edges[row, k]
                x1 = theta[i, 1]
                x2 = theta[i, 2]
                x3 = theta[i, 3]
                x4 = theta[i, 4]
                a += theta[i, 0]
                s1 += x1
                s2 += x2
                s3 += x3
                s4 += x4
                q += x1*x1 + x2*x2 + x3*x3 + x4*x4
            eta = beta + a + .5*c*(s1*s1 + s2*s2 + s3*s3 + s4*s4 - q) + offset[row]
            signed = -eta if y[row] else eta
            t = np.exp(-abs(signed))
            loss += max(signed, 0.) + np.log1p(t)
            residual = 1. / (1. + t) if signed >= 0. else t / (1. + t)
            if y[row]:
                residual = -residual
            beta_grad += residual
            rc = residual * c
            for k in range(m):
                i = edges[row, k]
                grad[i, 0] += residual
                grad[i, 1] += rc * (s1 - theta[i, 1])
                grad[i, 2] += rc * (s2 - theta[i, 2])
                grad[i, 3] += rc * (s3 - theta[i, 3])
                grad[i, 4] += rc * (s4 - theta[i, 4])
        return loss, beta_grad
    return kernel


_TWO = {(m, distance, weighted): _two(m, distance, weighted)
        for m in ORDERS for distance in (False, True) for weighted in (False, True)}
_FOUR = {m: _four(m) for m in ORDERS}
_NONE = np.empty(0)


def fast_loss(theta, beta, edges, y, offset, weight, target, grad):
    m, rank, weighted = edges.shape[1], theta.shape[1] - 1, weight is not None
    two = rank == 2 and target in (INNER, DISTANCE)
    if m not in ORDERS or not (two or rank == 4 and target == INNER and not weighted):
        return layer_loss(theta, beta, edges, y, offset, weight, target, grad)
    if grad.shape != theta.shape or not len(edges) == len(y) == len(offset) or weighted and len(weight) != len(edges):
        raise ValueError("The rows of the arrays do not match")
    if (theta.dtype != np.float64 or grad.dtype != np.float64 or offset.dtype != np.float64 or y.dtype != np.bool_
            or edges.dtype not in (np.dtype("int32"), np.dtype("int64"))):
        raise TypeError("Expected float64 parameters, Boolean responses and integer indices")
    if two:
        return _TWO[m, target == DISTANCE, weighted](theta, beta, edges, y, offset, weight if weighted else _NONE, grad)
    return _FOUR[m](theta, beta, edges, y, offset, grad)


def compile_kernels(rank=2, *, target=INNER, weighted=False):
    """Compile the kernels of all orders for one rank and model, so that no fit is timed with the compilation."""
    rng = np.random.default_rng(1)
    theta = rng.normal(size=(ORDERS[-1], rank + 1))
    for m in ORDERS:
        edges, y, offset = np.arange(m, dtype=np.int32)[None], np.array([True]), np.zeros(1)
        fast_loss(theta, 0., edges, y, offset, np.ones(1) if weighted else None, target, np.zeros_like(theta))
