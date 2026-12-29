"""A faster likelihood kernel for the rank-two inner-product model, used by the fits in experiments/joint.

`inner_loss` has the signature of `scale.likelihood.layer_loss` and returns the same loss and gradient bit for
bit for an unweighted layer of the inner-product model with rank two. Each order has its own compiled loop, so
the sums over the members of a possible hyperedge are unrolled. `fit` is `scale.fit.fit` with this kernel in
place of `layer_loss`; its fits are identical to those of `scale.fit.fit`, only faster.
"""
from math import sqrt
from types import FunctionType

import numpy as np
from numba import njit

import scale.fit
import scale.likelihood
from scale.design import ProductProposal
from scale.generate import generate
from scale.likelihood import INNER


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


def _specialize(m):
    # Each kernel has a fixed order m; numba removes the unused branches.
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
            positive = y[row]
            signed = -eta if positive else eta
            # The same exponential and divisions as scale.likelihood.logistic in both tails.
            t = np.exp(-abs(signed))
            loss += max(signed, 0.) + np.log1p(t)
            residual = 1. / (1. + t) if signed >= 0. else t / (1. + t)
            if positive:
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


_KERNELS = tuple(_specialize(m) for m in range(2, 10))


def inner_loss(theta, beta, edges, y, offset, weight, target, grad):
    """Loss of one layer; adds the gradient of the positions and degree parameters into `grad`."""
    if target != INNER or weight is not None:
        raise ValueError("The kernel handles unweighted layers of the inner-product model")
    if (theta.ndim != 2 or theta.shape[1] != 3 or grad.shape != theta.shape
            or edges.ndim != 2 or not 2 <= edges.shape[1] <= 9
            or y.shape != (len(edges),) or offset.shape != y.shape):
        raise ValueError("Expected rank two, orders two through nine and matching rows")
    if (theta.dtype != np.float64 or grad.dtype != np.float64 or offset.dtype != np.float64
            or y.dtype != np.bool_ or edges.dtype not in (np.dtype("int32"), np.dtype("int64"))):
        raise TypeError("Expected float64 parameters, Boolean outcomes and integer indices")
    return _KERNELS[edges.shape[1] - 2](theta, beta, edges, y, offset, grad)


def _rebind(func, **names):
    """A copy of `func` that looks up `names` in a modified copy of its module globals."""
    clone = FunctionType(func.__code__, dict(func.__globals__, **names), func.__name__, func.__defaults__,
                         func.__closure__)
    clone.__kwdefaults__ = func.__kwdefaults__
    return clone


optimize = _rebind(scale.likelihood.optimize, layer_loss=inner_loss)
fit = _rebind(scale.fit.fit, optimize=optimize)


def warm_up(seed=20261211):
    """Compile the numba code outside the fit clocks and check the kernel against layer_loss."""
    graph = generate(18, (2, 3, 4), seed)
    for method in ("scale", "seed", "uniform"):
        scale.fit.fit(graph, seed, method=method, steps=2)
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(16, 3))
    for m in range(2, 10):
        edges = np.stack([np.arange(m, dtype=np.int32), np.arange(1, m + 1, dtype=np.int32)])
        args = (theta, -1., edges, np.array([True, False]), np.array([.2, .4]), None, INNER)
        a, b = np.zeros_like(theta), np.zeros_like(theta)
        left, right = scale.likelihood.layer_loss(*args, a), inner_loss(*args, b)
        if np.array(left).tobytes() != np.array(right).tobytes() or a.tobytes() != b.tobytes():
            raise AssertionError(f"Kernel differs from layer_loss at order {m}")
        for h in ((m, m - 1) if m >= 3 else (m,)):
            proposal = ProductProposal(theta[:, 0], theta[:, 1:], m, rng, h=h)
            proposal.probabilities(proposal.draw(rng, 32))
