"""Fold-specific Poisson design. Pilot state is frozen across one total order."""

from dataclasses import dataclass

import numpy as np

from scale.design import ProductProposal, distinct_with_positives, inclusion_probability
from scale.directed import DirectedProposal, DirectedUniform
from scale.generate import rng_for
from scale.likelihood import INNER, scores
from scale.sampling import UniformEdges
from scale.tensor import order


@dataclass
class Layer:
    edges: np.ndarray
    y: np.ndarray
    offset: np.ndarray

    def __call__(self):
        yield self.edges, self.y, self.offset, None


def proposal(n, key, method, working, cfg, rng):
    directed = isinstance(key, tuple)
    if method == "uniform" or order(key) == 2:
        return DirectedUniform(n, *key) if directed else UniformEdges(n, key)
    if method != "scale" or working is None:
        raise ValueError("Missing SCALE working pilot")
    kw = dict(grid=cfg["grid"], epsilon=cfg["epsilon"])
    a, z = working.theta[:, 0], working.theta[:, 1:]
    if directed:
        return DirectedProposal(a[:n], a[n:], z[:n], z[n:], *key, rng, **kw)
    return ProductProposal(a, z, key, rng, **kw)


def budgets(key, positives, masks, gamma):
    counts = np.bincount(masks.fold(key, positives), minlength=2)
    mu = 2.0 * counts[::-1] / (1.0 - masks.fraction)
    return counts, mu, gamma * (mu + 1.0)


def calibration(q, delta, rng, count, min_accept):
    # Interpolate the ratio quantile in original units, computing its log stably.
    u = np.sort(delta(q.draw(rng, count)))
    if not np.all(np.isfinite(u)):
        raise ArithmeticError("Nonfinite thinning scores")
    loc = 0.99 * (count - 1)
    j = int(loc)
    frac = loc - j
    quant = u[j] if frac == 0 else np.logaddexp(u[j] + np.log1p(-frac), u[j + 1] + np.log(frac))
    accept = np.exp(np.minimum(0.0, u - quant)).mean()
    if accept < min_accept:
        return None, 1.0, float(accept)
    return -float(quant), float(accept), float(accept)


def compute_offset(q, raw, log_h):
    if not (
        np.all(q > 0)
        and np.all(q <= 1)
        and np.all(raw > 0)
        and np.all(np.isfinite(raw))
        and np.all(np.isfinite(log_h))
        and np.all(log_h <= 0)
    ):
        raise ArithmeticError("Invalid sampling intensity")
    loglam = np.log(q) + np.log(raw) + log_h
    pi = inclusion_probability(q, raw, np.exp(log_h))
    # Below this threshold, lambda and pi agree to machine precision.
    out = -loglam.copy()
    normal = loglam > -37.0
    out[normal] = -np.log(pi[normal])
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ArithmeticError("Invalid offset")
    return out


def sample_crossfit(train, key, masks, method, working, target, cfg, seed):
    positive = train.observed[key]
    if masks.test(key, positive).any():
        raise ValueError("Test edge passed to training")

    def rng(stage):
        return rng_for(seed, stage, *(key if isinstance(key, tuple) else (key,)))

    counts, mu, nom = budgets(key, positive, masks, cfg["gamma"])
    q = proposal(train.n, key, method, working, cfg, rng(21))

    def delta(e):
        return target.log_odds(key, e) - scores(working.theta, e, INNER)

    log_c, hbar, pre_h = None, 1.0, None
    if method == "scale" and order(key) > 2:
        log_c, hbar, pre_h = calibration(q, delta, rng(22), cfg["preliminary"], cfg["min_accept"])

    def log_h(e):
        return np.zeros(len(e)) if log_c is None else np.minimum(0.0, log_c + delta(e))

    raw = nom / hbar
    top = float(raw.max())
    draw_rng, accept_rng = rng(23), rng(24)
    count = int(draw_rng.poisson(top))
    kept = []
    train_draws = 0
    for i in range(0, count, 65536):
        block = q.draw(draw_rng, min(65536, count - i))
        block = block[~masks.test(key, block)]
        train_draws += len(block)
        rate = raw[masks.fold(key, block)] / top * np.exp(log_h(block))
        kept.append(block[accept_rng.random(len(block)) < rate])
    draws = np.concatenate(kept) if kept else np.empty((0, order(key)), np.int32)
    edges, y = distinct_with_positives(positive, draws)
    if y.sum() != len(positive) or masks.test(key, edges).any():
        raise AssertionError("Positive loss or test leakage")
    offset = compute_offset(q.probabilities(edges), raw[masks.fold(key, edges)], log_h(edges))
    info = dict(
        positive=len(positive),
        fold_counts=counts.tolist(),
        mu=mu.tolist(),
        nominal=nom.tolist(),
        raw=raw.tolist(),
        poisson_mean=top,
        raw_draws=count,
        training_draws=train_draws,
        thinned_draws=len(draws),
        retained=len(y),
        negative_count=len(y) - len(positive),
        log_C=log_c,
        preliminary_acceptance=pre_h,
        design_acceptance=hbar,
        fallback=pre_h is not None and log_c is None,
        nodes=len(getattr(q, "xi", [])),
        offset_quantiles=np.quantile(offset, [0, 0.5, 1]).tolist() if len(y) else [],
    )
    return Layer(edges, y, offset), info
