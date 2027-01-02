"""Generate Bernoulli hypergraphs and retain the calibration diagnostics."""
from dataclasses import dataclass
from math import comb, log, sqrt

import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, roots_hermitenorm
from scipy.stats import poisson

from scale.design import draw_from_suffix, interaction_scale, suffix_masses
from scale.directed import DirectedProposal
from scale.domain import candidate_chunks
from scale.hyperbolic import positions as hyperbolic_positions
from scale.likelihood import DISTANCE, HYPERBOLIC, INNER, TRIADIC, scores
from scale.weights import generate_weights


def rng_for(seed, stage, *keys):
    return np.random.default_rng([seed, stage, *keys])


def ring(n, rank, rng):
    if rank == 2:
        angle = rng.uniform(0, 2 * np.pi, n)
        directions = np.column_stack((np.cos(angle), np.sin(angle)))
    else:
        directions = rng.normal(size=(n, rank))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
    z = rng.lognormal(log(1.8), .12, n)[:, None] * directions + rng.normal(0, .12, (n, rank))
    return z - z.mean(axis=0)


def theta_for(n, rank, degree_sd, seed, target, stage=1):
    rng = rng_for(seed, stage)
    alpha = rng.normal(0, degree_sd, n)
    z = hyperbolic_positions(n, rng) if target == HYPERBOLIC else ring(n, rank, rng)
    return np.column_stack((alpha - alpha.mean(), z))


@njit(cache=True)
def _partition_masses(a, m):
    """One suffix row per quadrature node, updating degrees in descending order."""
    n, width = a.shape
    dp = np.zeros((m + 1, width))
    dp[0, :] = 1.
    for i in range(n - 1, -1, -1):
        for j in range(min(n - i, m), 0, -1):
            for k in range(width):
                dp[j, k] += a[i, k] * dp[j - 1, k]
    return dp[m]


class Envelope:
    """Finite positive Gaussian rule bounded below by a known fraction of its integral."""

    def __init__(self, theta, m, target):
        self.m = m
        self.chi, self.z = theta[:, 0].copy(), theta[:, 1:]
        rank = self.z.shape[1]
        c_m = interaction_scale(m, rank)
        self.gap = 0.
        if target == HYPERBOLIC:
            self.axes = None
            self.shape = (1,)
            self.component_logs = np.array([self._log_partition(self.chi)])
        else:
            # At d_m = c_m / 2 the distance score has the same Gaussian
            # integral, with -m c_m ||z_i||^2 / 2 in the vertex factor.
            penalty = m * c_m if target == DISTANCE else c_m
            self.chi -= penalty / 2 * np.square(self.z).sum(axis=1)
            if target == TRIADIC and m >= 3:
                # Drop nonpositive triples and apply AM-GM to the rest.
                # A negative coordinate can occur only with another negative
                # and a positive. There are at most floor((m - 1)^2 / 4)
                # such pairs among the remaining m - 1 coordinates.
                c_tri = .5 / sqrt(rank * comb(m, 3))
                multiplicities = np.where(self.z < 0, (m - 1)**2 // 4, comb(m - 1, 2))
                self.chi += c_tri / 3 * (multiplicities * np.abs(self.z**3)).sum(axis=1)
            ordered = np.sort(self.z, axis=0)
            radius = np.maximum(np.abs(ordered[:m].sum(0)), np.abs(ordered[-m:].sum(0)))
            means = c_m * radius**2 / 2
            self.shape = tuple(max(3, int(poisson.isf(.025 / rank, mean)) + 1) for mean in means)
            self.gap = float(sum(poisson.sf(k - 1, mean) for k, mean in zip(self.shape, means)))
            if not np.isfinite(self.gap) or self.gap > .025:
                raise ArithmeticError("Quadrature envelope is too loose")
            self.axes = []
            for size in self.shape:
                x, xi = roots_hermitenorm(size)
                self.axes.append((x * sqrt(c_m), np.log(xi / sqrt(2 * np.pi))))
            self.component_logs = np.empty(self.shape)
            if rank >= 3:
                self._batched_partitions()
            else:
                for index in np.ndindex(self.shape):
                    log_a, log_xi = self._component(index)
                    self.component_logs[index] = self._log_partition(log_a) + log_xi
        self.log_H = float(logsumexp(self.component_logs))
        self.risk_size = comb(len(theta), m)

    def _component(self, index):
        a, xi = self.chi.copy(), 0.
        if self.axes is not None:
            for j, coordinate in enumerate(index):
                x, log_xi = self.axes[j]
                a += x[coordinate] * self.z[:, j]
                xi += log_xi[coordinate]
        return a, xi

    def _log_partition(self, log_a):
        shift = log_a.max()
        return log(suffix_masses(np.exp(log_a - shift), self.m)[0, self.m]) + self.m * shift

    def _batched_partitions(self):
        # Rank four can have millions of Cartesian nodes. Reuse the common
        # prefix and compute only D(0,m) until a node receives an actual draw.
        x, log_xi = self.axes[-1]
        last = self.z[:, -1, None] * x
        for prefix in np.ndindex(self.shape[:-1]):
            base, log_prior = self._component(prefix)
            log_a = base[:, None] + last
            shifts = log_a.max(axis=0)
            log_a -= shifts
            np.exp(log_a, out=log_a)
            masses = _partition_masses(log_a, self.m)
            log_masses = np.array([log(mass) for mass in masses])
            self.component_logs[prefix] = log_masses + self.m * shifts + (log_prior + log_xi)

    def log_weight(self, edges):
        result = self.chi[edges].sum(axis=1)
        if self.axes is not None:
            sums = self.z[edges].sum(axis=1)
            for j, (x, xi) in enumerate(self.axes):
                result += logsumexp(sums[:, j, None] * x + xi, axis=1)
        return result

    def batches(self, rng, count, batch=65536):
        probabilities = np.exp(self.component_logs.ravel() - self.log_H)
        allocations = rng.multinomial(count, probabilities / probabilities.sum()).reshape(self.shape)
        for index in zip(*np.nonzero(allocations)):
            log_a, _ = self._component(index)
            table = suffix_masses(np.exp(log_a - log_a.max()), self.m)
            number = allocations[index]
            for start in range(0, number, batch):
                take = min(batch, number - start)
                yield draw_from_suffix(table, rng.random((take, self.m)))


@dataclass
class Graph:
    truth: np.ndarray
    beta: dict
    expected: dict
    observed: dict
    diagnostics: dict
    target: int
    weights: dict | None
    alpha_w: np.ndarray | None

    def predict(self, key, edges):
        score = scores(self.truth, edges, self.target)
        return probability(self.beta[key], score, self.target)


def probability(beta, score, target):
    if target == HYPERBOLIC:
        return expit(beta) * expit(score)
    return expit(beta + score)


def calibrate(scores_cal, inverse_q, expected, target):
    """Solve the expected-count equation with enumerated or importance-weighted candidates."""
    if target == HYPERBOLIC:
        multiplier = expected / np.dot(expit(scores_cal), inverse_q)
        if not 0 < multiplier < 1:
            raise ArithmeticError("The calibrated hyperbolic multiplier is outside (0, 1)")
        return log(multiplier / (1 - multiplier))
    return brentq(lambda b: np.dot(expit(b + scores_cal), inverse_q) - expected, -160., 50., xtol=1e-12)


def _event_mean(factor, log_H, key):
    """Check the Poisson sampler's numeric range before drawing any responses."""
    mean = factor * np.exp(log_H)
    limit = np.iinfo(np.int64).max
    if not 0. < mean < limit - 10 * sqrt(limit):
        raise ArithmeticError(f"Unrepresentable Poisson envelope at {key}: mean={mean}")
    return float(mean)


def bernoulli_layer(theta, m, expected, rng, rng_cal, target, calibration_count=1_000_000,
                    *, beta_only=False):
    n = len(theta)
    total = comb(n, m)
    if total <= 5_000_000:
        chunks = list(candidate_chunks(n, m))
        score = np.concatenate([scores(theta, edges, target) for edges in chunks])
        beta = calibrate(score, np.ones(total), expected, target)
        p = probability(beta, score, target)
        if beta_only:
            return beta
        keep = rng.random(total) < p
        return np.concatenate(chunks)[keep], beta, dict(calibration="exact", expected=float(p.sum()))
    envelope = Envelope(theta, m, target)
    calibration_scores, log_q = [], []
    for edges in envelope.batches(rng_cal, calibration_count):
        calibration_scores.append(scores(theta, edges, target))
        log_q.append(envelope.log_weight(edges) - envelope.log_H)
    calibration_scores = np.concatenate(calibration_scores)
    inverse_q = np.exp(-np.concatenate(log_q)) / calibration_count
    beta = calibrate(calibration_scores, inverse_q, expected, target)
    if beta_only:
        return beta
    moment = probability(beta, calibration_scores, target) * inverse_q * calibration_count
    weight_rse = float(moment.std(ddof=1) / (sqrt(calibration_count) * moment.mean()))
    if target == HYPERBOLIC:
        multiplier = expit(beta)
        factor = multiplier / (1 - multiplier)
    else:
        factor = np.exp(beta) / (1 - envelope.gap)
    event_mean = _event_mean(factor, envelope.log_H, m)
    count = rng.poisson(event_mean)
    kept = []
    max_acceptance = 0.
    for edges in envelope.batches(rng, count):
        score = scores(theta, edges, target)
        if target == HYPERBOLIC:
            hazard = -np.log1p(-probability(beta, score, target))
            accept = hazard * np.exp(-envelope.log_weight(edges)) / factor
        else:
            hazard = np.logaddexp(0., beta + score)
            accept = hazard * np.exp(-envelope.log_weight(edges)) / factor
        if not np.all((0. <= accept) & (accept <= 1 + 1e-10)):
            raise ArithmeticError("Bernoulli generation exceeded its Poisson envelope")
        max_acceptance = max(max_acceptance, float(accept.max()))
        good = edges[rng.random(len(edges)) < accept]
        if len(good):
            kept.append(good)
    edges = np.unique(np.concatenate(kept), axis=0) if kept else np.empty((0, m), np.int32)
    return edges, beta, dict(calibration="importance", draws=calibration_count,
                             calibration_relative_se=weight_rse, envelope_events=int(count),
                             envelope_event_mean=event_mean, max_acceptance=max_acceptance,
                             relative_hermite_gap=envelope.gap, generation_shape=list(envelope.shape))


def directed_layer(theta, key, expected, rng, rng_cal, count):
    n = len(theta) // 2
    m_t, m_h = key
    z = theta[:, 1:]
    alpha = theta[:, 0]
    c_m = interaction_scale(m_t + m_h, z.shape[1])
    ordered_t, ordered_h = np.sort(z[:n], axis=0), np.sort(z[n:], axis=0)
    radius = np.maximum(np.abs(ordered_t[:m_t].sum(0) + ordered_h[:m_h].sum(0)),
                        np.abs(ordered_t[-m_t:].sum(0) + ordered_h[-m_h:].sum(0)))
    # This is the generation envelope only. The fitted designs keep their own rule.
    means = c_m * radius**2 / 2
    grid = max(20, int(np.max(poisson.isf(.025 / z.shape[1], means))) + 1)
    gap = float(poisson.sf(grid - 1, means).sum())
    if not np.isfinite(gap) or gap > .025:
        raise ArithmeticError("Directed quadrature envelope is too loose")
    proposal = DirectedProposal(alpha[:n], alpha[n:], z[:n], z[n:], m_t, m_h, rng_cal,
                                epsilon=0., grid=grid, cache_tables=False)
    candidates = proposal.draw(rng_cal, count)
    s = scores(theta, candidates, INNER)
    w = 1. / (count * proposal.probabilities(candidates))
    beta = calibrate(s, w, expected, INNER)
    factor = np.exp(beta) / (1 - gap)
    event_mean = _event_mean(factor, proposal.log_H, key)
    raw_count = rng.poisson(event_mean)
    draws = proposal.draw(rng, raw_count)
    accept = (np.logaddexp(0., beta + scores(theta, draws, INNER))
              * np.exp(-proposal.log_weight(draws)) / factor)
    if not np.all((0. <= accept) & (accept <= 1 + 1e-10)):
        raise ArithmeticError("Directed Bernoulli generation exceeded the envelope")
    return np.unique(draws[rng.random(raw_count) < accept], axis=0), beta, dict(
        calibration="importance", draws=count, generation_grid=grid, relative_hermite_gap=gap,
        envelope_events=int(raw_count), envelope_event_mean=event_mean,
        max_acceptance=float(accept.max(initial=0.)),
        calibration_relative_se=float((expit(beta + s)*w).std(ddof=1)*sqrt(count)/expected))


def generate(n, orders, seed, *, degree_sd=.5, dyad=12, rank=2, target=INNER,
             directed=False, weighted=False, calibration_count=1_000_000, fixed_truth_seed=None, density=1.):
    """`density` multiplies the mean degrees: 20 at every order, or `dyad` at order two and 5 for every pair of sizes."""
    latent_seed = seed if fixed_truth_seed is None else fixed_truth_seed
    truth = theta_for(n, rank, degree_sd, latent_seed, target)
    if directed:
        truth = np.concatenate((truth, theta_for(n, rank, degree_sd, latent_seed, INNER, stage=2)))
    beta, expected, observed, diagnostics = {}, {}, {}, {}
    for key in orders:
        keys = key if directed else (key,)
        rng = rng_for(seed, 10, *keys)
        rng_cal = rng_for(latent_seed, 11, *keys)
        if directed:
            expected[key] = density * 5 * n / sum(key)
            observed[key], beta[key], diagnostics[key] = directed_layer(truth, key, expected[key],
                                                                       rng, rng_cal, calibration_count)
        else:
            expected[key] = density * (dyad if key == 2 else 20) * n / key
            observed[key], beta[key], diagnostics[key] = bernoulli_layer(
                truth, key, expected[key], rng, rng_cal, target, calibration_count)
    alpha_w, weights = None, None
    if weighted:
        alpha_w = rng_for(seed, 4).normal(0, .3, n)
        alpha_w -= alpha_w.mean()
        weights = {m: generate_weights(edges, alpha_w, rng_for(seed, 12, m))
                   for m, edges in observed.items()}
    return Graph(truth, beta, expected, observed, diagnostics, target, weights, alpha_w)
