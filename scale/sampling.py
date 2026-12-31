"""Sampling primitives shared by the proposals, the fits and the evaluation."""

from math import comb

import numpy as np
from numba import njit


@njit(cache=True)
def logadd(x, y):
    if x < y:
        x, y = y, x
    if y == -np.inf:
        return x
    return x + np.log1p(np.exp(y - x))


@njit(cache=True)
def draw_component(dp, uniforms):
    count, h = uniforms.shape
    n = len(dp) - 1
    out = np.empty((count, h), np.int32)
    for t in range(count):
        i = 0
        for pos in range(h):
            j = h - pos
            goal = dp[i, j] + np.log1p(-uniforms[t, pos])
            lo, hi = i, n - j + 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if dp[mid, j] >= goal:
                    lo = mid
                else:
                    hi = mid
            out[t, pos] = lo
            i = lo + 1
    return out


@njit(cache=True)
def complete_batch(n, m, seeds, rng):
    # Rejection among at most m selected vertices. Avoid allocating [n] per draw.
    count, h = seeds.shape
    out = np.empty((count, m), np.int32)
    out[:, :h] = seeds
    for i in range(count):
        for j in range(h, m):
            while True:
                node = rng.integers(0, n)
                if node not in out[i, :j]:
                    out[i, j] = node
                    break
        out[i].sort()
    return out


@njit(cache=True)
def log_edge_esp(log_nodes, edges, h, log_features):
    length, m = edges.shape
    out = np.full(length, -np.inf)
    # e_h(a)=prod(a)*e_(m-h)(1/a) minimizes the degree of the local recurrence.
    use_inverse = m - h < h
    degree = min(h, m - h)
    dp = np.empty(degree + 1)
    for t in range(length):
        for k in range(len(log_features)):
            total = log_features[k]
            dp[:] = -np.inf
            dp[0] = 0.0
            for i in range(m):
                value = log_nodes[k, edges[t, i]]
                if use_inverse:
                    total += value
                    value = -value
                for j in range(min(degree, i + 1), 0, -1):
                    dp[j] = logadd(dp[j], value + dp[j - 1])
            out[t] = logadd(out[t], total + dp[degree])
    return out


@njit(cache=True)
def axis_log_mass(value, nodes, log_weights):
    largest = -np.inf
    for j in range(len(nodes)):
        largest = max(largest, log_weights[j] + value * nodes[j])
    total = 0.0
    for j in range(len(nodes)):
        total += np.exp(log_weights[j] + value * nodes[j] - largest)
    return largest + np.log(total)


class UniformEdges:
    def __init__(self, n, m):
        self.n, self.m, self.risk_size = n, m, comb(n, m)

    def draw(self, rng, count):
        return complete_batch(self.n, self.m, np.empty((count, 0), np.int32), rng)

    def probabilities(self, edges):
        return np.full(len(edges), 1 / self.risk_size)


class CenteringBasis:
    """QR of [e_j-e_n] via cumulative sums, up to immaterial column signs."""

    def __init__(self, n):
        self.j = np.arange(1, n, dtype=float)[:, None]
        self.scale = 1 / np.sqrt(self.j * (self.j + 1))

    def forward(self, u):
        part = u * self.scale
        tail = np.cumsum(part[::-1], axis=0)[::-1]
        result = np.empty((len(u) + 1, u.shape[1]))
        result[:-1] = tail - (self.j + 1) * part
        result[-1] = tail[0]
        return result

    def adjoint(self, z):
        return self.scale * (np.cumsum(z[:-1], axis=0) + z[-1] - (self.j + 1) * z[:-1])
