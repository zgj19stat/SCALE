"""Exact sums of squared errors over the likely hyperedges of a pair of fits, for the comparison with CINE."""

from math import comb, exp, floor, log, sqrt
import numpy as np
from numba import njit
from scale.likelihood import INNER, logistic

VISIT_LIMIT = 50_000_000


@njit(cache=True)
def _logit(theta, beta, edge, c):
    a, u, v, squares = 0.0, 0.0, 0.0, 0.0
    for i in edge:
        x, y = theta[i, 1], theta[i, 2]
        a += theta[i, 0]
        u += x
        v += y
        squares += x * x + y * y
    return beta + a + 0.5 * c * (u * u + v * v - squares)


@njit(cache=True)
def _scan(theta, beta, m, active, threshold, previous, limit):
    """Accumulate both errors over each unique hit. Never retain a partial pass."""
    c = 1.0 / sqrt(m * (m - 1.0))
    h = sqrt(2.0 / c)
    t = theta[active]
    n = len(t)
    offset = t[:, 0] - 0.5 * c * (t[:, 1] ** 2 + t[:, 2] ** 2)
    # The m largest/smallest coordinates bound the possible subset sums.
    xs, ys = np.sort(t[:, 1]), np.sort(t[:, 2])
    totals = np.zeros(2)
    own = 0.0
    visited = hits = 0
    ind, edge = np.zeros(m, np.int64), np.zeros(m, np.int64)
    partial = np.zeros(m + 1)
    for ix in range(floor(xs[:m].sum() / h) - 1, floor(xs[-m:].sum() / h) + 3):
        for iy in range(floor(ys[:m].sum() / h) - 1, floor(ys[-m:].sum() / h) + 3):
            gx, gy = h * ix, h * iy
            f = offset + c * (gx * t[:, 1] + gy * t[:, 2])
            order = np.argsort(-f)
            sorted_f = f[order]
            # Tangent at (gx,gy) loses c/2 times the squared distance.
            cutoff = threshold - 0.5 - 1.0e-8 - beta[active] + 0.5 * c * (gx * gx + gy * gy)
            depth = 0
            ind[0] = 0
            while depth >= 0:
                start = ind[depth]
                need = m - depth
                upper = partial[depth]
                if start + need <= n:
                    for j in range(start, start + need):
                        upper += sorted_f[j]
                if start + need > n or upper < cutoff:
                    depth -= 1
                    if depth >= 0:
                        ind[depth] += 1
                    continue
                if need > 1:
                    partial[depth + 1] = partial[depth] + sorted_f[start]
                    depth += 1
                    ind[depth] = start + 1
                    continue
                visited += 1
                if visited > limit:
                    return False, visited, 0, 0.0, np.zeros(2)
                # Sum coordinates in canonical order for an unambiguous owner.
                for j in range(m):
                    v = order[ind[j]]
                    k = j
                    while k and edge[k - 1] > v:
                        edge[k] = edge[k - 1]
                        k -= 1
                    edge[k] = v
                ind[depth] += 1
                u, v = 0.0, 0.0
                for i in edge:
                    u += t[i, 1]
                    v += t[i, 2]
                if floor(u / h + 0.5) != ix or floor(v / h + 0.5) != iy:
                    continue
                a = _logit(t, beta[active], edge, c)
                if a < threshold:
                    continue
                b = _logit(theta[1 - active], beta[1 - active], edge, c)
                p = logistic(_logit(theta[2], beta[2], edge, c))
                err = (logistic(a) - p) ** 2
                own += err
                if active == 1 and b >= previous:
                    continue
                hits += 1
                totals[active] += err
                totals[1 - active] += (logistic(b) - p) ** 2
    return True, visited, hits, own, totals


@njit(cache=True)
def _membership(theta, beta, edges, cuts):
    m = edges.shape[1]
    c = 1.0 / sqrt(m * (m - 1.0))
    mask = np.zeros(len(edges), np.bool_)
    for j in range(len(edges)):
        edge = edges[j]
        for k in range(2):
            if _logit(theta[k], beta[k], edge, c) >= cuts[k]:
                mask[j] = True
                break
    return mask


class Census:
    """Possible hyperedges whose log odds under one of the two fits exceed a cutoff, found by a search that never uses the
    evaluation draws."""

    def __init__(self, graph, estimates, m, draws, visit_limit=VISIT_LIMIT):
        labels = tuple(sorted(estimates))
        models = [estimates[k] for k in labels] + [graph]
        self.theta = np.stack([x.theta for x in models[:2]] + [graph.truth])
        self.beta = np.array([x.beta[m] for x in models], dtype=float)
        if (
            self.theta.shape[-1] != 3
            or not 3 <= m <= 5
            or any(x.target != INNER for x in models)
            or not np.isfinite(self.theta).all()
            or not np.isfinite(self.beta).all()
        ):
            raise ValueError("Expected finite rank-two inner-product fits")
        risk = comb(len(graph.truth), m)
        stop = max(-11.0, min(-2.0, 0.5 * log(2000.0 / risk)))
        self.cuts = np.full(2, np.inf)
        self.totals = np.zeros(2)
        self.size = 0
        self.steps = {}
        for i, name in enumerate(labels):
            steps = []
            threshold = -2.0
            hit, total = 0, np.zeros(2)
            while True:
                ok, visited, new_hits, own, new_total = _scan(
                    self.theta, self.beta, m, i, threshold, self.cuts[0], visit_limit
                )
                steps.append(dict(threshold=threshold, complete=bool(ok), visits=visited))
                if not ok:
                    break
                self.cuts[i] = threshold
                hit, total = new_hits, new_total
                if threshold <= stop or risk * exp(2 * threshold) / (0.2 * draws) <= 0.002 * own:
                    break
                threshold = max(stop, threshold - 2.0)
            self.steps[name] = steps
            self.size += hit
            self.totals += total
        self.info = dict(
            candidates=self.size,
            steps=self.steps,
            thresholds=[float(x) if np.isfinite(x) else None for x in self.cuts],
        )
        if not 0 <= self.size <= risk or not np.all(np.isfinite(self.totals)):
            raise ArithmeticError("Invalid exact sum")
        self.exact = dict(zip(labels, self.totals))

    def contains(self, edges):
        return _membership(self.theta, self.beta, np.sort(edges, axis=1), self.cuts)
