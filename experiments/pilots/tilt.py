"""Tilted mixture proposal for prediction-error numerators in the weak-dyad pilot comparison.

For order m and each distinct (latent matrix, intercept) pair among the truth and the fitted methods (mass 80%
split equally over the labels, identical pairs merged), the proposal integrates a tangent bound on the
edge probability over a polar grid of directions (48 angles, rings of spacing 2 / sqrt(2 c), up to
the sum of the m largest position norms plus two rings). Each grid node is a product-form component
exp(lambda (a_i + c r <u, z_i>)) whose exponent lambda in (0, 2) minimizes the integrated bound (19 bisections);
nodes with relative mass below 1e-12 are dropped. A uniform component keeps 20% of the mass.

Draws come in 16 blocks of 62,500 per order; block b of order m uses default_rng([seed, 841311, 1, m, b]).
"""
import json
from hashlib import sha256
from math import ceil, comb, fsum, isfinite, log, sqrt

import numpy as np
from numba import njit

from scale.design import draw_from_suffix, suffix_masses
from scale.evaluate import _Contributions

N = 1_000_000
BATCHES = 16
STREAM = 841311
ANGLES = 48
BISECTIONS = 19
UNIFORM = .20
EPS = 1.e-12
CHUNK = 48


@njit(cache=True)
def _partition(values, shift, lam, mass, deriv):
    """e_m of exp(lam (v - shift)) and its log slope in the original linear score."""
    mass[:] = 0.
    deriv[:] = 0.
    mass[0] = 1.
    m = len(mass) - 1
    n = len(values)
    for i in range(n - 1, -1, -1):
        v = values[i]
        w = np.exp(lam * (v - shift))
        for j in range(min(n - i, m), 0, -1):
            deriv[j] += w * (deriv[j - 1] + v * mass[j - 1])
            mass[j] += w * mass[j - 1]
    z = mass[m]
    if not isfinite(z) or z < 1.e-210 or not isfinite(deriv[m]):
        raise ValueError("ill-conditioned tilt partition")
    return z, deriv[m] / z


@njit(cache=True)
def _node(values, intercept, m):
    """Minimize the integrated tangent bound over lambda; its derivative increases strictly."""
    shift = values.max()
    lo, hi = 0., 2.
    mass, deriv = np.empty(m + 1), np.empty(m + 1)
    for _ in range(BISECTIONS):
        lam = (lo + hi) * .5
        z, slope = _partition(values, shift, lam, mass, deriv)
        if intercept + slope + log(lam / (2. - lam)) > 0.:
            hi = lam
        else:
            lo = lam
    lam = (lo + hi) * .5
    z, slope = _partition(values, shift, lam, mass, deriv)
    penalty = lam * log(.5 * lam) + (2. - lam) * log(.5 * (2. - lam))
    log_score = log(z) + lam * (m * shift + intercept) + penalty
    return lam, shift, z, log_score, intercept + slope


@njit(cache=True)
def _plan(a, axes, m, c, beta, rings, step):
    """Columns: ring, angle, lambda, shift, partition, log mass, endpoint slope."""
    schedule = np.empty((1 + ANGLES * rings, 7))
    v = np.empty(len(a))
    i = 0
    for j in range(rings + 1):
        radius = step * j
        radial = c * radius
        intercept = beta - .5 * radial * radius
        area = c * step * step * (j / ANGLES if j else .125)
        for d in range(ANGLES if j else 1):
            for t in range(len(a)):
                v[t] = a[t] + radial * axes[d, t]
            lam, shift, z, score, endpoint = _node(v, intercept, m)
            schedule[i, 0] = j
            schedule[i, 1] = d
            schedule[i, 2] = lam
            schedule[i, 3] = shift
            schedule[i, 4] = z
            schedule[i, 5] = score + log(lam * area)
            schedule[i, 6] = endpoint
            i += 1
    return schedule


@njit(cache=True)
def _matrix(a, axes, schedule, c, step):
    out = np.empty((len(a), len(schedule)))
    for j in range(len(schedule)):
        row = schedule[j]
        radial = c * (step * int(row[0]))
        for i in range(len(a)):
            v = a[i] + radial * axes[int(row[1]), i]
            out[i, j] = np.exp(row[2] * (v - row[3]))
    return out


@njit(cache=True)
def _add(matrix, weights, edges, result):
    width = matrix.shape[1]
    temp = np.empty(width)
    for i in range(len(edges)):
        for j in range(width):
            temp[j] = weights[j]
        for t in range(edges.shape[1]):
            v = edges[i, t]
            for j in range(width):
                temp[j] *= matrix[v, j]
        result[i] += temp.sum()


class _Anchor:
    def __init__(self, m, theta, beta, mass):
        z = theta[:, 1:]
        self.c = 1. / sqrt(m * (m - 1))
        self.step = 2. / sqrt(2. * self.c)
        lengths = np.hypot(z[:, 0], z[:, 1])
        rings = ceil(fsum(np.partition(lengths, len(z) - m)[-m:]) / self.step) + 2
        self.a = theta[:, 0] - .5 * self.c * (z * z).sum(1)
        self.axes = np.stack([z[:, 0] * np.cos(t) + z[:, 1] * np.sin(t) for t in 2 * np.pi * np.arange(ANGLES) / ANGLES])
        nodes = _plan(self.a, self.axes, m, self.c, beta, rings, self.step)
        logs = nodes[:, 5]
        unscaled = np.exp(logs - logs.max())
        p = unscaled / fsum(unscaled)
        keep = p >= EPS / len(p)
        self.nodes = np.ascontiguousarray(nodes[keep])
        self.probs = mass * (p[keep] / fsum(p[keep]))

    def pieces(self):
        for start in range(0, len(self.nodes), CHUNK):
            yield start, _matrix(self.a, self.axes, self.nodes[start:start + CHUNK], self.c, self.step)


def _key(theta, beta):
    """Ordering key of an anchor; the order fixes how the random streams are consumed."""
    record = dict(beta=[float(beta)], theta=sha256(np.ascontiguousarray(theta, dtype="<f8")).hexdigest())
    return sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Mixture:
    """labels: dict name -> (theta, beta at order m), including the truth."""

    def __init__(self, m, labels):
        self.m, self.n = m, len(next(iter(labels.values()))[0])
        groups = {}
        for name, (theta, beta) in sorted(labels.items()):
            groups.setdefault(_key(theta, beta), []).append(name)
        self.laws = []
        for _, names in sorted(groups.items()):
            theta, beta = labels[names[0]]
            self.laws.append(_Anchor(m, theta, float(beta), (1. - UNIFORM) * len(names) / len(labels)))
        self.probs = np.concatenate([a.probs for a in self.laws] + [np.array([UNIFORM])])

    def draw(self, seed, count=N, lane=1):
        width = count // BATCHES
        rngs = [np.random.default_rng([seed, STREAM, lane, self.m, b]) for b in range(BATCHES)]
        counts = np.stack([rng.multinomial(width, self.probs) for rng in rngs])
        samples = np.empty((BATCHES, width, self.m), dtype=np.int32)
        cursor = np.zeros(BATCHES, dtype=np.int64)

        def add(k, column):
            hits = np.flatnonzero(counts[:, k])
            if len(hits):
                table = suffix_masses(np.ascontiguousarray(column), self.m)
                for b in hits:
                    size = counts[b, k]
                    samples[b, cursor[b]:cursor[b] + size] = draw_from_suffix(table, rngs[b].random((size, self.m)))
                    cursor[b] += size

        offset = 0
        for law in self.laws:
            for start, x in law.pieces():
                for j in range(x.shape[1]):
                    add(offset + start + j, x[:, j])
            offset += len(law.nodes)
        add(offset, np.ones(self.n))
        return samples

    def density(self, edges):
        result = np.full(len(edges), UNIFORM / comb(self.n, self.m))
        for law in self.laws:
            ratios = law.probs / law.nodes[:, 4]
            for start, x in law.pieces():
                _add(x, ratios[start:start + x.shape[1]], edges, result)
        return result


def tilted_numerators(graph, fits, seed, m, count=N):
    """Numerator totals sum_e (p_hat_e - p_e)^2 of every fit at order m, from the tilted mixture draws."""
    labels = {"truth": (graph.truth, graph.beta[m])} | {k: (f.theta, f.beta[m]) for k, f in fits.items()}
    law = Mixture(m, labels)
    draws = law.draw(seed, count)
    density = law.density(draws.reshape(-1, m)).reshape(draws.shape[:-1])
    totals = {name: _Contributions() for name in fits}
    for edges, q in zip(draws, density):
        w = 1. / (count * q)
        p = graph.predict(m, edges)
        for name, point in fits.items():
            totals[name].add(w * np.square(point.predict(m, edges) - p), True)
    return {name: acc.total for name, acc in totals.items()}
