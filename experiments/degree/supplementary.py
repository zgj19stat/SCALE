"""Importance-sampling estimates of the prediction-error integrals used in the supplement.

The original evaluation (scale.evaluate.evaluate) estimates, for each order m, the numerator
sum_e (p_hat_e - p_e)^2 of every method and the denominator sum_e p_e^2 from 10^6 draws of a proposal built from
the truth. For the degree-heterogeneity and pilot comparisons the supplement reports an additional estimate of
the numerators from a common defensive mixture:

    20% uniform over m-subsets, and 80% split equally between the truth and the fitted methods, each anchor
    (a distinct latent matrix) contributing 60 product-form components exp(power * (a_i + c m r <u, z_i>)),
    for 20 directions u, and three (power, radius) pairs; c = 1 / sqrt(m (m - 1)).

Draws come in 16 blocks of 62,500 per order; block b of order m uses default_rng([seed, 840992, 1, m, b]).
The denominators stay those of the original evaluation, except where `envelope_denominator` re-estimates them
(degree heterogeneity with standard deviation one, orders six to nine) from 10^6 draws of the Gaussian-rule
envelope of the tilted truth (2 alpha_i, sqrt(2) z_i), block b using PCG64([seed, 846331, 1, m, b]).
"""
from fractions import Fraction
from hashlib import sha256
from math import comb, fsum, sqrt

import numpy as np
from numba import njit
from scipy.special import expit

from scale.design import draw_from_suffix, interaction_scale, suffix_masses
from scale.evaluate import _Contributions
from scale.generate import Envelope
from scale.likelihood import INNER, scores
from scale.sampling import axis_log_mass

N = 1_000_000
BATCHES = 16
MIXTURE_STREAM = 840992
ENVELOPE_STREAM = 846331
ANGLES = 20
LADDER = ((1.25, 1.8), (2., 2.8), (2., 4.4))


def anchor_key(theta):
    """Anchors are ordered by this key; the order fixes how the random streams are consumed."""
    return sha256(np.ascontiguousarray(theta, dtype="<f8")).hexdigest()


def anchor_weights(thetas):
    """Mass 4 / (5 G) for each of the G labels (truth and methods), pooled over identical matrices."""
    mass = {}
    for theta in thetas:
        key = anchor_key(theta)
        mass[key] = mass.get(key, Fraction(0)) + Fraction(4, 5 * len(thetas))
    return {key: float(mass[key]) for key in sorted(mass)}


@njit(cache=True)
def _add_density(x, weight, edges, out):
    factors = np.empty(x.shape[1])
    for i in range(len(edges)):
        for j in range(x.shape[1]):
            factors[j] = weight[j]
        for t in range(edges.shape[1]):
            row = edges[i, t]
            for j in range(x.shape[1]):
                factors[j] *= x[row, j]
        out[i] += factors.sum()


class Mixture:
    """Defensive mixture over rank-two anchors (equal weight per label, identical matrices merged)."""

    def __init__(self, m, thetas):
        self.m, self.n = m, len(thetas[0])
        self.anchors = {anchor_key(t): t for t in thetas}
        self.weights = anchor_weights(thetas)
        self.probs = np.array([.2] + [w / 60 for w in self.weights.values() for _ in range(60)])
        self.partitions = {}

    def matrix(self, key):
        a = self.anchors[key]
        c = 1 / sqrt(self.m * (self.m - 1))
        z = a[:, 1:]
        base = a[:, 0] - .5 * c * (z * z).sum(1)
        x = np.empty((self.n, 60))
        j = 0
        for t in 2 * np.pi * np.arange(ANGLES) / ANGLES:
            axis = z[:, 0] * np.cos(t) + z[:, 1] * np.sin(t)
            for power, r in LADDER:
                v = power * (base + c * self.m * r * axis)
                x[:, j] = np.exp(np.maximum(v - v.max(), -40.))
                j += 1
        return x

    def draw(self, seed, count=N, lane=1):
        width = count // BATCHES
        rngs = [np.random.default_rng([seed, MIXTURE_STREAM, lane, self.m, b]) for b in range(BATCHES)]
        counts = np.stack([r.multinomial(width, self.probs) for r in rngs])
        samples = np.empty((BATCHES, width, self.m), dtype=np.int32)
        cursor = np.zeros(BATCHES, dtype=np.int64)

        def column(k, v):
            table = suffix_masses(np.ascontiguousarray(v), self.m)
            for b in np.flatnonzero(counts[:, k]):
                size = counts[b, k]
                samples[b, cursor[b]:cursor[b] + size] = draw_from_suffix(table, rngs[b].random((size, self.m)))
                cursor[b] += size
            return table[0, self.m]

        column(0, np.ones(self.n))
        for i, key in enumerate(self.weights):
            x = self.matrix(key)
            self.partitions[key] = np.array([column(1 + 60 * i + j, x[:, j]) for j in range(60)])
        return samples

    def density(self, edges):
        out = np.full(len(edges), .2 / comb(self.n, self.m))
        for key, mass in self.weights.items():
            _add_density(self.matrix(key), (mass / 60) / self.partitions[key], edges, out)
        return out


def mixture_numerators(graph, fits, seed, m, count=N):
    """Numerator totals sum_e (p_hat_e - p_e)^2 of every fit at order m, from the mixture draws."""
    law = Mixture(m, [graph.truth] + [fits[name].theta for name in sorted(fits)])
    draws = law.draw(seed, count)
    density = law.density(draws.reshape(-1, m)).reshape(draws.shape[:-1])
    totals = {name: _Contributions() for name in fits}
    for edges, q in zip(draws, density):
        w = 1. / (count * q)
        p = graph.predict(m, edges)
        for name, point in fits.items():
            totals[name].add(w * np.square(point.predict(m, edges) - p), True)
    return {name: acc.total for name, acc in totals.items()}


@njit(cache=False)
def _log_weights(edges, chi, z, x0, w0, x1, w1):
    out = np.empty(len(edges))
    for j in range(len(edges)):
        s = t = u = 0.
        for v in edges[j]:
            s += chi[v]
            t += z[v, 0]
            u += z[v, 1]
        out[j] = s + axis_log_mass(t, x0, w0) + axis_log_mass(u, x1, w1)
    return out


def envelope_denominator(theta, beta, seed, m, count=N, lane=1):
    """sum_e p_e^2 at order m from the envelope of the tilted truth (rank two)."""
    law = Envelope(theta * np.array([2., sqrt(2.), sqrt(2.)]), m, INNER)
    log_mass = law.component_logs.ravel()
    probs = np.exp(log_mass - law.log_H)
    order = np.argsort(probs, kind="stable")  # largest component last
    probs = probs[order] / probs.sum()
    rngs = [np.random.Generator(np.random.PCG64([seed, ENVELOPE_STREAM, lane, m, b])) for b in range(BATCHES)]
    width = count // BATCHES
    allocations = np.stack([r.multinomial(width, probs) for r in rngs])
    edges = np.empty((BATCHES, width, m), dtype=np.int32)
    cursor = np.zeros(BATCHES, dtype=np.int64)
    for col in np.flatnonzero(allocations.sum(axis=0)):
        a, _ = law._component(np.unravel_index(order[col], law.shape))
        table = suffix_masses(np.exp(a - a.max()), m)
        for b in np.flatnonzero(allocations[:, col]):
            size = allocations[b, col]
            edges[b, cursor[b]:cursor[b] + size] = draw_from_suffix(table, rngs[b].random((size, m)))
            cursor[b] += size
    acc = _Contributions()
    for e in edges:
        q = np.exp(_log_weights(e, law.chi, law.z, *law.axes[0], *law.axes[1]) - law.log_H)
        acc.add(np.square(expit(scores(theta, e, INNER) + beta)) / (count * q), True)
    return acc.total


def pooled(numerators, denominators):
    """Relative root mean squared error pooled over orders."""
    return sqrt(fsum(numerators.values()) / fsum(denominators.values()))
