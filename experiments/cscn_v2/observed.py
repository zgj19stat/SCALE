"""real_data.design.sample_crossfit with diagnostics on the very same uniforms."""

import numpy as np

from experiments.real_data.design import (
    Layer,
    budgets,
    calibration,
    compute_offset,
    proposal,
)
from scale.design import distinct_with_positives
from scale.generate import rng_for
from scale.likelihood import INNER, scores
from scale.tensor import order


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
    pure = 0
    sum_h = 0.0
    for i in range(0, count, 65536):
        block = q.draw(draw_rng, min(65536, count - i))
        block = block[~masks.test(key, block)]
        train_draws += len(block)
        h = np.exp(log_h(block))
        rate = raw[masks.fold(key, block)] / top * h
        u = accept_rng.random(len(block))
        pure += int(np.count_nonzero(u < h))
        sum_h += float(h.sum())
        kept.append(block[u < rate])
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
        pure_draws=pure,
        sum_h=sum_h,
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
    print(
        f"  layer={key} calibration={hbar:.5f} raw={count} pure={pure} after_fold={len(draws)} retained={len(y)}",
        flush=True,
    )
    return Layer(edges, y, offset), info
