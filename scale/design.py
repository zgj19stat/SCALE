"""Product-form proposals, Poisson sampling and inclusion probabilities."""
from itertools import product
from math import comb, log, sqrt
from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import logsumexp, roots_hermitenorm

from scale.sampling import UniformEdges
from scale.sampling import complete_batch, logadd, log_edge_esp
from scale.sampling import axis_log_mass


def interaction_scale(m, rank):
    return 1 / sqrt(rank * comb(m, 2))


def nodes(m, rank, rng, *, count=144, grid=None, c_m=None):
    c_m = interaction_scale(m, rank) if c_m is None else c_m
    if grid is None and rank >= 3:
        return rng.normal(size=(count, rank)) * sqrt(c_m), np.full(count, 1 / count), None
    x, xi = roots_hermitenorm(12 if grid is None else grid)
    x = x * sqrt(c_m)
    xi = xi / sqrt(2 * np.pi)
    idx = np.array(list(product(range(len(x)), repeat=rank)))
    return x[idx], xi[idx].prod(axis=1), (x, np.log(xi))


@njit(cache=True)
def suffix_masses(a_ki, h):
    n = len(a_ki)
    dp = np.zeros((n + 1, h + 1))
    dp[:, 0] = 1.
    for i in range(n - 1, -1, -1):
        for j in range(1, min(n - i, h) + 1):
            dp[i, j] = dp[i + 1, j] + a_ki[i] * dp[i + 1, j - 1]
    return dp


@njit(cache=True)
def draw_from_suffix(dp, uniforms):
    count, h = uniforms.shape
    n = len(dp) - 1
    out = np.empty((count, h), np.int32)
    for row in range(count):
        start = 0
        for pos in range(h):
            size = h - pos
            target = dp[start, size] * (1 - uniforms[row, pos])
            lo, hi = start, n - size + 1
            while lo + 1 < hi:
                index = (lo + hi) // 2
                if dp[index, size] >= target:
                    lo = index
                else:
                    hi = index
            out[row, pos] = lo
            start = lo + 1
    return out


@njit(cache=True)
def grid_log_weight(z, chi, edges, h, x, log_xi):
    count, m = edges.shape
    rank = z.shape[1]
    result = np.empty(count)
    summed = np.empty(rank)
    for row in range(count):
        summed[:] = 0.
        base = 0.
        for i in edges[row]:
            base += chi[i]
            for dim in range(rank):
                summed[dim] += z[i, dim]
        log_weight = -np.inf
        if h == m:
            log_weight = base
            for dim in range(rank):
                log_weight += axis_log_mass(summed[dim], x, log_xi)
        else:
            for i in edges[row]:
                term = base - chi[i]
                for dim in range(rank):
                    term += axis_log_mass(summed[dim] - z[i, dim], x, log_xi)
                log_weight = logadd(log_weight, term)
        result[row] = log_weight
    return result


class ProductProposal:
    """The proposal with product form, mixed with the uniform distribution. With h = m - 1 it draws a seed of m - 1 vertices
    and adds one uniform vertex (seed completion)."""

    def __init__(self, alpha, z, m, rng, *, epsilon=.2, h=None, count=144, grid=None):
        self.n, rank = z.shape
        self.m, self.h = m, m if h is None else h
        if not 2 <= self.h <= m <= self.n or not 0 <= epsilon <= 1:
            raise ValueError("Invalid order, seed size or uniform weight")
        if self.h not in (m - 1, m):
            raise ValueError("Expected h = m or h = m - 1")
        self.epsilon = epsilon
        self.risk_size = comb(self.n, m)
        c_m = interaction_scale(self.m, rank)
        self.zeta, self.xi, self.grid = nodes(self.h, rank, rng, count=count, grid=grid, c_m=c_m)
        self.z = z
        self.chi = alpha - .5 * c_m * np.square(z).sum(axis=1)
        self.log_a = self.chi + self.zeta @ z.T
        shift = self.log_a.max(axis=1)
        a = np.exp(self.log_a - shift[:, None])
        self.tables = [suffix_masses(row, self.h) for row in a]
        masses = np.log([table[0, self.h] for table in self.tables])
        masses += self.h * shift + np.log(self.xi)
        self.log_H = logsumexp(masses)
        self.component_p = np.exp(masses - self.log_H)
        self.component_p /= self.component_p.sum()
        self.multiplications = len(self.xi) * (self.n * self.h - comb(self.h, 2))

    def draw(self, rng, count):
        guided = rng.binomial(count, 1 - self.epsilon)
        allocation = rng.multinomial(guided, self.component_p)
        seeds = np.empty((guided, self.h), dtype=np.int32)
        start = 0
        for k in np.flatnonzero(allocation):
            size = allocation[k]
            seeds[start:start + size] = draw_from_suffix(self.tables[k], rng.random((size, self.h)))
            start += size
        if self.m == self.h:
            completed = seeds
        else:
            completed = complete_batch(self.n, self.m, seeds, rng)
        uniform = complete_batch(self.n, self.m, np.empty((count - guided, 0), np.int32), rng)
        return np.concatenate((completed, uniform))

    def log_weight(self, edges):
        if self.grid is None:
            return log_edge_esp(self.log_a, edges, self.h, np.log(self.xi))
        return grid_log_weight(self.z, self.chi, edges, self.h, *self.grid)

    def probabilities(self, edges):
        log_guided = self.log_weight(edges) - self.log_H - log(comb(self.n - self.h, self.m - self.h))
        return (1 - self.epsilon) * np.exp(log_guided) + self.epsilon / self.risk_size


class CINEProposal:
    """The design of CINE: seeds of m - 1 vertices from the enumerated distribution of their scores, with degree parameters."""

    def __init__(self, alpha, z, m):
        from scale.domain import candidate_chunks, choose_table
        from scale.likelihood import INNER, scores

        self.n, rank = z.shape
        self.m, self.h = m, m - 1
        self.risk_size = comb(self.n, m)
        self.completions = self.n - self.h
        self.c_m = sqrt(comb(m, 2) / rank) / comb(self.h, 2)
        self.alpha, self.z = alpha, z
        self.theta = np.column_stack((alpha, z * (self.c_m / interaction_scale(self.h, rank))**.5))
        self.block_size = 262_144
        self.seed_count = comb(self.n, self.h)
        blocks = (self.seed_count + self.block_size - 1) // self.block_size
        if self.risk_size > np.iinfo(np.int64).max or blocks * 16 > (1 << 30):
            raise OverflowError("CINE exact seed indexing exceeds its storage limit")
        self.choose = choose_table(self.n, self.h)
        self.start = perf_counter()
        masses = np.empty(blocks)
        for block, seeds in enumerate(candidate_chunks(self.n, self.h, self.block_size)):
            masses[block] = logsumexp(scores(self.theta, seeds, INNER))
            if perf_counter() - self.start > 7200:
                raise TimeoutError("CINE seed normalization exceeded two hours")
        self.log_H = logsumexp(masses)
        probabilities = np.exp(masses - self.log_H)
        self.component_p = probabilities / probabilities.sum()

    def log_seed_weight(self, seeds):
        z = self.z[seeds]
        pair = np.square(z.sum(axis=1)).sum(axis=1) - np.square(z).sum(axis=(1, 2))
        return self.alpha[seeds].sum(axis=1) + .5 * self.c_m * pair

    def draw(self, rng, count):
        from scale.domain import _unrank, enumerate_chunk

        guided = rng.binomial(count, .8)
        counts = rng.multinomial(guided, self.component_p)
        seeds = np.empty((guided, self.h), np.int32)
        cursor = 0
        for block in np.flatnonzero(counts):
            start = block * self.block_size
            size = min(self.block_size, self.seed_count - start)
            first = _unrank(np.array([start]), self.n, self.h, self.choose)[0]
            local = np.empty((size, self.h), np.int32)
            enumerate_chunk(first, self.n, size, local)
            log_weight = self.log_seed_weight(local)
            cdf = np.exp(log_weight - log_weight.max()).cumsum()
            selected = np.searchsorted(cdf, rng.random(counts[block]) * cdf[-1], side="right")
            seeds[cursor:cursor + counts[block]] = local[selected]
            cursor += counts[block]
            if perf_counter() - self.start > 7200:
                raise TimeoutError("CINE seed sampling exceeded two hours")
        return np.concatenate((complete_batch(self.n, self.m, seeds, rng),
                               UniformEdges(self.n, self.m).draw(rng, count - guided)))

    def probabilities(self, edges):
        result = np.full(len(edges), -np.inf)
        for omitted in range(self.m):
            seed = edges[:, [j for j in range(self.m) if j != omitted]]
            result = np.logaddexp(result, self.log_seed_weight(seed))
        return .2 / self.risk_size + .8 * np.exp(result - self.log_H) / self.completions


class CINESampler:
    """The CINE design of CINEProposal with its normalizing constant and draws from the suffix recursion.

    The seed weight exp(sum alpha + c sum_{i<j} z_i'z_j) over (m - 1)-subsets is a Gaussian integral of product
    weights. The Gauss-Hermite rule is taken large enough that its relative error is below 1e-10 for every seed, so
    the design equals the enumerated one up to rounding. Its running time says nothing about the enumeration.
    """

    def __init__(self, alpha, z, m, *, tolerance=1e-10, coefficient=None):
        from scipy.stats import poisson

        self.n, rank = z.shape
        self.m, self.h = m, m - 1
        self.risk_size = comb(self.n, m)
        self.completions = self.n - self.h
        self.c_m = coefficient or sqrt(comb(m, 2) / rank) / comb(self.h, 2)
        self.alpha, self.z = alpha, z
        ordered = np.sort(z, axis=0)
        radius = np.maximum(np.abs(ordered[:self.h].sum(0)), np.abs(ordered[-self.h:].sum(0)))
        mean = float((self.c_m * radius**2 / 2).max())
        # A rule with L nodes is exact through degree 2L - 1, so the even terms below L are kept in full.
        self.grid = int(poisson.isf(tolerance / rank, mean)) + 2
        zeta, xi, _ = nodes(self.h, rank, None, grid=self.grid, c_m=self.c_m)
        log_a = alpha - .5 * self.c_m * np.square(z).sum(axis=1) + zeta @ z.T
        shift = log_a.max(axis=1)
        self.tables = [suffix_masses(row, self.h) for row in np.exp(log_a - shift[:, None])]
        with np.errstate(divide="ignore"):
            masses = np.log([table[0, self.h] for table in self.tables]) + self.h * shift + np.log(xi)
        self.log_H = logsumexp(masses)
        self.component_p = np.exp(masses - self.log_H)
        self.component_p /= self.component_p.sum()

    def draw(self, rng, count):
        guided = rng.binomial(count, .8)
        allocation = rng.multinomial(guided, self.component_p)
        seeds, start = np.empty((guided, self.h), np.int32), 0
        for k in np.flatnonzero(allocation):
            size = allocation[k]
            seeds[start:start + size] = draw_from_suffix(self.tables[k], rng.random((size, self.h)))
            start += size
        return np.concatenate((complete_batch(self.n, self.m, seeds, rng),
                               UniformEdges(self.n, self.m).draw(rng, count - guided)))


CINESampler.log_seed_weight = CINEProposal.log_seed_weight
CINESampler.probabilities = CINEProposal.probabilities


def inclusion_probability(q_m, B_m_raw, h_m=1.):
    return -np.expm1(-B_m_raw * q_m * h_m)


class Thinning:
    """Acceptance probabilities of the thinned design, fixed by a separate preliminary sample."""

    def __init__(self, proposal, score_difference, budget, rng, count=20_000):
        self.score_difference = score_difference
        preliminary = proposal.draw(rng, count)
        log_ratios = np.asarray(score_difference(preliminary))
        self.log_C_m = -float(np.log(np.quantile(np.exp(log_ratios - log_ratios.max()), .99))
                              + log_ratios.max())
        mean_h_m = np.exp(np.minimum(0., self.log_C_m + log_ratios)).mean()
        self.B_m_raw = budget / mean_h_m
        self.budget = budget

    def h_m(self, edges):
        return np.exp(np.minimum(0., self.log_C_m + self.score_difference(edges)))


def distinct_with_positives(positives, draws):
    """Distinct hyperedges among the present ones and the draws, with their responses."""
    combined = np.concatenate((positives, draws))
    if not len(combined):
        return combined, np.empty(0, dtype=np.bool_)
    order = np.lexsort(combined.T[::-1])
    sorted_rows = combined[order]
    first = np.empty(len(combined), dtype=np.bool_)
    first[0] = True
    first[1:] = np.any(sorted_rows[1:] != sorted_rows[:-1], axis=1)
    return sorted_rows[first], order[first] < len(positives)


def sample(proposal, positives, budget, rng, *, thinning=None, inverse_weight=False):
    B_m_raw = budget if thinning is None else thinning.B_m_raw
    raw_count = rng.poisson(B_m_raw)
    if thinning is None:
        draws = proposal.draw(rng, raw_count)
    else:
        kept = []
        for start in range(0, raw_count, 262_144):
            block = proposal.draw(rng, min(raw_count - start, 262_144))
            kept.append(block[rng.random(len(block)) < thinning.h_m(block)])
        draws = np.concatenate(kept) if kept else np.empty((0, proposal.m), np.int32)
    edges, positive = distinct_with_positives(positives, draws)
    if int(positive.sum()) != len(positives):
        raise ValueError("Observed edges must be distinct")
    edges = np.concatenate((edges[positive], edges[~positive]))
    q_m = proposal.probabilities(edges)
    h_m = 1. if thinning is None else thinning.h_m(edges)
    pi = inclusion_probability(q_m, B_m_raw, h_m)
    if not np.all((pi > 0.) & (pi <= 1.)):
        raise ArithmeticError("Inclusion probabilities outside (0, 1]")
    y = np.arange(len(edges)) < len(positives)
    offset = np.zeros(len(pi)) if inverse_weight else -np.log(pi)
    weight = np.where(y, 1., 1. / pi) if inverse_weight else None
    receipt = dict(positive=len(positives), retained=len(edges), raw_draws=int(raw_count),
                   thinned_draws=len(draws), raw_to_retained=float(raw_count / max(len(edges), 1)),
                   negative_count=len(edges) - len(positives),
                   suffix_multiplications=getattr(proposal, "multiplications", 0),
                   nodes=len(proposal.xi) if hasattr(proposal, "xi") else None,
                   log_C_m=0. if thinning is None else thinning.log_C_m,
                   B_m_raw_over_B_m=float(B_m_raw / budget))
    return edges, y, offset, weight, receipt
