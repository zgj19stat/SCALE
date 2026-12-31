"""Compiled losses of the inner-product model with rank two and rank four, one loop per order.

`rank_two` and `rank_four` have the signature of `scale.likelihood.layer_loss` and return the same loss and gradient for
unweighted hyperedges of orders two through nine, the first bit for bit. Only the speed differs: the sums over the members
of a hyperedge are unrolled."""
from math import sqrt

import numpy as np
from numba import njit

from scale.likelihood import INNER

ORDERS = range(2, 10)


@njit(inline="always", fastmath=False)
def _accumulate(theta, i, state):
    a, sx, xx, sy, yy = state
    x = theta[i, 1]
    y = theta[i, 2]
    return a + theta[i, 0], sx + x, xx + x*x, sy + y, yy + y*y


@njit(inline="always", fastmath=False)
def _scatter(grad, theta, i, residual, c, sx, sy):
    # Multiply residual * (c * delta) in this order; forming residual * c first changes the last bits.
    grad[i, 0] += residual
    grad[i, 1] += residual * (c * (sx - theta[i, 1]))
    grad[i, 2] += residual * (c * (sy - theta[i, 2]))


def _two(m):
    # The order m is a constant of each kernel, so the compiler removes the unused branches.
    @njit(fastmath=False)
    def kernel(theta, beta, edges, y, offset, grad):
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
            score, sx, xx, sy, yy = state
            score += .5 * c * (sx*sx - xx)
            score += .5 * c * (sy*sy - yy)
            eta = beta + score + offset[row]
            signed = -eta if y[row] else eta
            t = np.exp(-abs(signed))
            loss += max(signed, 0.) + np.log1p(t)
            residual = 1. / (1. + t) if signed >= 0. else t / (1. + t)
            if y[row]:
                residual = -residual
            beta_grad += residual
            _scatter(grad, theta, edges[row, 0], residual, c, sx, sy)
            _scatter(grad, theta, edges[row, 1], residual, c, sx, sy)
            if m >= 3:
                _scatter(grad, theta, edges[row, 2], residual, c, sx, sy)
            if m >= 4:
                _scatter(grad, theta, edges[row, 3], residual, c, sx, sy)
            if m >= 5:
                _scatter(grad, theta, edges[row, 4], residual, c, sx, sy)
            if m >= 6:
                _scatter(grad, theta, edges[row, 5], residual, c, sx, sy)
            if m >= 7:
                _scatter(grad, theta, edges[row, 6], residual, c, sx, sy)
            if m >= 8:
                _scatter(grad, theta, edges[row, 7], residual, c, sx, sy)
            if m >= 9:
                _scatter(grad, theta, edges[row, 8], residual, c, sx, sy)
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


_TWO = {m: _two(m) for m in ORDERS}
_FOUR = {m: _four(m) for m in ORDERS}


def _check(theta, edges, y, offset, weight, target, grad, rank):
    if target != INNER or weight is not None:
        raise ValueError("The kernel handles unweighted hyperedges of the inner-product model")
    if theta.shape[1] != rank + 1 or grad.shape != theta.shape or edges.shape[1] not in ORDERS \
            or not len(edges) == len(y) == len(offset):
        raise ValueError(f"Expected rank {rank}, orders two through nine and matching rows")
    if (theta.dtype != np.float64 or grad.dtype != np.float64 or offset.dtype != np.float64 or y.dtype != np.bool_
            or edges.dtype not in (np.dtype("int32"), np.dtype("int64"))):
        raise TypeError("Expected float64 parameters, Boolean responses and integer indices")


def rank_two(theta, beta, edges, y, offset, weight, target, grad):
    _check(theta, edges, y, offset, weight, target, grad, 2)
    return _TWO[edges.shape[1]](theta, beta, edges, y, offset, grad)


def rank_four(theta, beta, edges, y, offset, weight, target, grad):
    _check(theta, edges, y, offset, weight, target, grad, 4)
    return _FOUR[edges.shape[1]](theta, beta, edges, y, offset, grad)


def compile_kernels(rank):
    """Compile the kernels of all orders for rank two or four."""
    rng = np.random.default_rng(1)
    theta = rng.normal(size=(9, rank + 1))
    for m in ORDERS:
        edges, y, offset = np.arange(m, dtype=np.int32)[None], np.array([True]), np.zeros(1)
        (rank_two if rank == 2 else rank_four)(theta, 0., edges, y, offset, None, INNER, np.zeros_like(theta))
