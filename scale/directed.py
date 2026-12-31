"""Proposals for directed hyperedges with disjoint tails and heads, by the recursion of the undirected ones."""
from math import comb

import numpy as np
from numba import njit
from scipy.special import logsumexp

from scale.design import grid_log_weight, interaction_scale, nodes


@njit(cache=True)
def directed_suffix(a_t, a_h, m_t, m_h):
    n = len(a_t)
    dp = np.zeros((n + 1, m_t + 1, m_h + 1))
    dp[:, 0, 0] = 1.
    for i in range(n - 1, -1, -1):
        for j_t in range(m_t + 1):
            for j_h in range(m_h + 1):
                if not 1 <= j_t + j_h <= n - i:
                    continue
                value = dp[i + 1, j_t, j_h]
                if j_t:
                    value += a_t[i] * dp[i + 1, j_t - 1, j_h]
                if j_h:
                    value += a_h[i] * dp[i + 1, j_t, j_h - 1]
                dp[i, j_t, j_h] = value
    return dp


@njit(cache=True)
def directed_draw(dp, a_t, a_h, uniforms, roles):
    count, m = uniforms.shape
    n = len(a_t)
    m_t, m_h = dp.shape[1] - 1, dp.shape[2] - 1
    out = np.empty((count, m), np.int32)
    for row in range(count):
        j_t, j_h, start = m_t, m_h, 0
        for pos in range(m):
            level = dp[start, j_t, j_h] * (1 - uniforms[row, pos])
            lo, hi = start, n - j_t - j_h + 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if dp[mid, j_t, j_h] >= level:
                    lo = mid
                else:
                    hi = mid
            tail = a_t[lo] * dp[lo + 1, j_t - 1, j_h] if j_t else 0.
            head = a_h[lo] * dp[lo + 1, j_t, j_h - 1] if j_h else 0.
            if not j_h or (j_t and roles[row, pos] * (tail + head) < tail):
                out[row, m_t - j_t] = lo
                j_t -= 1
            else:
                out[row, m - j_h] = lo + n
                j_h -= 1
            start = lo + 1
    return out


@njit(cache=True)
def directed_uniform(n, m_t, m_h, count, rng):
    m = m_t + m_h
    out = np.empty((count, m), np.int32)
    for row in range(count):
        for j in range(m):
            while True:
                node = rng.integers(0, n)
                if node not in out[row, :j]:
                    out[row, j] = node
                    break
        out[row, :m_t].sort()
        out[row, m_t:].sort()
        out[row, m_t:] += n
    return out


class DirectedUniform:
    def __init__(self, n, m_t, m_h):
        self.n, self.m_t, self.m_h = n, m_t, m_h
        self.m = m_t + m_h
        self.risk_size = comb(n, m_t) * comb(n - m_t, m_h)

    def draw(self, rng, count):
        return directed_uniform(self.n, self.m_t, self.m_h, count, rng)

    def probabilities(self, edges):
        return np.full(len(edges), 1. / self.risk_size)


class DirectedProposal(DirectedUniform):
    """Store tails as 0,...,n-1 and heads as n,...,2n-1."""

    def __init__(self, alpha_t, alpha_h, z_t, z_h, m_t, m_h, rng, epsilon=.2, grid=12,
                 *, cache_tables=True):
        super().__init__(len(alpha_t), m_t, m_h)
        self.epsilon = epsilon
        self.z = np.concatenate((z_t, z_h))
        self.alpha = np.concatenate((alpha_t, alpha_h))
        rank = self.z.shape[1]
        c_m = interaction_scale(self.m, rank)
        self.zeta, self.xi, self.grid = nodes(self.m, rank, rng, grid=grid)
        self.chi = self.alpha - .5 * c_m * np.square(self.z).sum(axis=1)
        self.log_a = self.chi + self.zeta @ self.z.T
        shifts_t = self.log_a[:, :self.n].max(axis=1)
        shifts_h = self.log_a[:, self.n:].max(axis=1)
        self.a_t = np.exp(self.log_a[:, :self.n] - shifts_t[:, None])
        self.a_h = np.exp(self.log_a[:, self.n:] - shifts_h[:, None])
        # The generator can need many more nodes than the fitted design. Only
        # the (0, m_t, m_h) entry is needed to allocate draws to components.
        tables = (directed_suffix(a_t, a_h, m_t, m_h) for a_t, a_h in zip(self.a_t, self.a_h))
        self.tables = list(tables) if cache_tables else None
        source = self.tables if cache_tables else tables
        masses = np.log([table[0, m_t, m_h] for table in source])
        masses += m_t * shifts_t + m_h * shifts_h + np.log(self.xi)
        self.log_H = logsumexp(masses)
        self.component_p = np.exp(masses - self.log_H)
        self.component_p /= self.component_p.sum()
        self.multiplications = len(self.xi) * sum(
            (self.n - j_t - j_h + 1) * (int(j_t > 0) + int(j_h > 0))
            for j_t in range(m_t + 1) for j_h in range(m_h + 1)
        )

    def draw(self, rng, count):
        guided = rng.binomial(count, 1 - self.epsilon)
        allocation = rng.multinomial(guided, self.component_p)
        mixed = super().draw(rng, count - guided)
        groups = [mixed]
        for k in np.flatnonzero(allocation):
            size = allocation[k]
            table = (self.tables[k] if self.tables is not None else
                     directed_suffix(self.a_t[k], self.a_h[k], self.m_t, self.m_h))
            groups.append(directed_draw(table, self.a_t[k], self.a_h[k],
                                        rng.random((size, self.m)), rng.random((size, self.m))))
        return np.concatenate(groups)

    def log_weight(self, edges):
        return grid_log_weight(self.z, self.chi, edges, self.m, *self.grid)

    def probabilities(self, edges):
        return ((1 - self.epsilon) * np.exp(self.log_weight(edges) - self.log_H)
                + self.epsilon / self.risk_size)
