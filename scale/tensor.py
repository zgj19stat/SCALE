"""Order-adjusted tensor occurrence likelihood, shared by one- and two-sided graphs."""

from dataclasses import dataclass
from math import comb, log, sqrt

import numpy as np
from numba import njit
from scipy.special import log_expit, logit

from scale.balanced import solve


def order(key):
    return sum(key) if isinstance(key, tuple) else key


def risk_size(n, key):
    if isinstance(key, tuple):
        a, b = key
        return comb(n, a) * comb(n - a, b)
    return comb(n, key)


def features(k):
    m = order(k)
    return np.array([1.0, log(m)] + ([k[0] / m, (k[0] / m) ** 2] if isinstance(k, tuple) else []))


@njit(cache=True)
def tensor_scores(w, edges):
    m = edges.shape[1]
    out = np.zeros(len(edges))
    for j, row in enumerate(edges):
        for k in range(w.shape[1]):
            v = 1.0
            for i in row:
                v *= w[i, k]
            out[j] += v
        out[j] /= sqrt(m)
    return out


def log_odds(b, f):
    # logit(sigmoid(b) * sigmoid(f)), including saturated positive arguments.
    return -np.logaddexp(np.logaddexp(-b, -f), -b - f)


@njit(cache=True)
def tensor_layer_loss(w, b, edges, y, offset, grad):
    """Sum a single layer. Accumulate dL/dW in grad and return (loss, dL/db)."""
    m, r = edges.shape[1], w.shape[1]
    coeff = 1.0 / sqrt(m)
    pre = np.ones((m + 1, r))
    value, db = 0.0, 0.0
    for j, row in enumerate(edges):
        f = 0.0
        for k in range(r):
            for h in range(m):
                pre[h + 1, k] = pre[h, k] * w[row[h], k]
            f += pre[m, k]
        f *= coeff
        # The derivatives of eta use normalized weights, never 1 - rounded p.
        mx = max(-b, -f, -b - f)
        a, c, d = np.exp(-b - mx), np.exp(-f - mx), np.exp(-b - f - mx)
        total = a + c + d
        eta = -mx - np.log(total) + offset[j]
        s = -eta if y[j] else eta
        u = np.exp(-abs(s))
        value += max(0.0, s) + np.log1p(u)
        residual = (1.0 if s >= 0 else u) / (1.0 + u)
        if y[j]:
            residual = -residual
        db += residual * (a + d) / total
        df = coeff * residual * (c + d) / total
        for k in range(r):
            suffix = 1.0
            for h in range(m - 1, -1, -1):
                grad[row[h], k] += df * pre[h, k] * suffix
                suffix *= w[row[h], k]
    return value, db


@dataclass
class TensorEstimate:
    n: int
    w: np.ndarray
    beta: np.ndarray
    deviations: dict
    optimizer: dict

    def intercept(self, key):
        # A target pilot extrapolates its trend to unseen layers.
        return float(
            features(key) @ self.beta + self.deviations.get(key, 0.0) - log(risk_size(self.n, key))
        )

    def log_p(self, key, edges):
        return log_expit(self.intercept(key)) + log_expit(tensor_scores(self.w, edges))

    def log_odds(self, key, edges):
        return log_odds(self.intercept(key), tensor_scores(self.w, edges))

    def predict(self, key, edges):
        return np.exp(self.log_p(key, edges))


class Objective:
    """Likelihood of the tensor model over given batches of hyperedges, without degree parameters or centering."""

    def __init__(self, n, shape, layers, ridge, layer_ridge):
        self.n, self.shape, self.layers = n, shape, layers
        self.ridge, self.layer_ridge = ridge, layer_ridge
        self.keys = tuple(layers)
        self.xmat = np.stack([features(k) for k in self.keys])
        self.log_n = np.array([log(risk_size(n, k)) for k in self.keys])
        self.dim = int(np.prod(shape))
        self.cut = self.dim + self.xmat.shape[1]

    def unpack(self, x):
        return x[: self.dim].reshape(self.shape), x[self.dim : self.cut], x[self.cut :]

    def pack(self, est):
        return np.r_[est.w.ravel(), est.beta, [est.deviations.get(k, 0.0) for k in self.keys]]

    def start(self, w, counts, t, previous=None):
        # Only initialize seen layers. Future counts never enter a pilot.
        rate = np.array(
            [min(0.8, 2 * (counts[k] + 0.5) / (t * risk_size(self.n, k) + 1)) for k in self.keys]
        )
        raw = logit(rate) + self.log_n
        if previous is not None:
            beta = previous.beta
            d = raw - self.xmat @ beta
            for i, k in enumerate(self.keys):
                d[i] = previous.deviations.get(k, d[i])
        else:
            beta = np.zeros(self.xmat.shape[1])
            beta[0] = raw.mean()
            d = raw - beta[0]
        return np.r_[w.ravel(), beta, d]

    def __call__(self, x):
        w, beta, d = self.unpack(x)
        b = self.xmat @ beta + d - self.log_n
        grad = np.zeros_like(w)
        gb = np.zeros(len(d))
        loss = 0.0
        for j, key in enumerate(self.keys):
            for edges, y, offset, weight in self.layers[key]():
                if weight is not None:
                    raise ValueError("Tensor likelihood requires offsets, not IPW")
                val, slope = tensor_layer_loss(w, b[j], edges, y, offset, grad)
                loss += val
                gb[j] += slope
        loss += 0.5 * self.ridge * np.square(w).sum()
        loss += 0.5 * self.layer_ridge * (d @ d + beta[1:] @ beta[1:])
        grad += self.ridge * w
        trend = self.xmat.T @ gb
        trend[1:] += self.layer_ridge * beta[1:]
        return float(loss), np.r_[grad.ravel(), trend, gb + self.layer_ridge * d]


def optimize(n, w, layers, counts, cfg, steps, *, t=1.0, previous=None):
    obj = Objective(n, w.shape, layers, cfg["ridge"], cfg["layer_ridge"])
    start = obj.start(w, counts, t, previous)
    masses = np.array([float(counts[k]) for k in layers])
    norm = max(1.0, masses.sum())
    degree = max(1.0, sum(order(k) * counts[k] for k in layers) / n)
    scales = np.sqrt(np.maximum(1.0, np.r_[np.square(obj.xmat).T @ masses, masses] / degree))
    bounds = [(-6.0, 6.0)] * obj.dim + [(-40.0, 40.0)] * (len(start) - obj.dim)
    options = dict(maxiter=steps, gtol=cfg["gtol"], ftol=cfg["ftol"], maxls=40)

    def normalized(x):
        loss, grad = obj(x)
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise ArithmeticError("Nonfinite tensor objective")
        return loss / norm, grad / norm

    result = solve(normalized, start, bounds, options, scales)
    pos, beta, d = obj.unpack(result.x)
    loss = float(result.fun * norm)
    zero = result.x.copy()
    zero[: obj.dim] = 0.0
    zero_loss = obj(zero)[0]
    at_bound = int((np.abs(result.x) >= np.asarray(bounds)[:, 1] - 1e-9).sum())
    opt = dict(
        converged=bool(result.success),
        message=str(result.message),
        objective=loss,
        iterations=int(result.nit),
        evaluations=int(result.nfev),
        normalizer=float(norm),
        projected_gradient_inf=float(result.physical_pg),
        bounds_hit=at_bound,
        zero_interaction_loss=zero_loss,
        improvement_vs_zero=zero_loss - loss,
        max_abs_position=float(np.max(np.abs(pos))),
        degenerate=bool(zero_loss - loss <= 1e-9 * max(1.0, abs(loss))),
    )
    return TensorEstimate(n, pos, beta, dict(zip(obj.keys, d)), opt)
