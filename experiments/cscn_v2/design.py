"""Poisson superposition for the single CSCN experiment. No held-out edges."""

import numpy as np

from .observed import sample_crossfit as unchanged
from experiments.real_data.design import Layer, budgets, calibration, proposal
from scale.design import distinct_with_positives
from scale.directed import DirectedUniform
from scale.generate import rng_for
from scale.likelihood import INNER, scores
from scale.tensor import order


def offset(qg, log_h, size, nominal, eps, hhat):
    # qg is the pure guided law. Both terms apply to every retained row,
    # including positives, independently of which stream made the draw.
    if not (0 < eps < 1 and 0 < hhat <= 1 and (nominal > 0).all()):
        raise ValueError("invalid design")
    lg = np.log(nominal * (1 - eps) / hhat) + qg + log_h
    lu = np.log(nominal * eps) - np.log(float(size))
    intensity = np.exp(np.logaddexp(lg, lu))
    pi = -np.expm1(-intensity)
    if not (np.isfinite(pi).all() and (pi > 0).all() and (pi <= 1).all()):
        raise ArithmeticError("invalid inclusion probability")
    return -np.log(pi)


def sample(train, key, masks, method, working, target, cfg, seed):
    if masks.fraction or not train.directed:
        raise ValueError("Only for the full citation graph")
    if key == (1, 1):
        assert method == "uniform"
        return unchanged(train, key, masks, method, working, target, cfg, seed)
    assert method == "scale" and cfg["min_accept"] == 0
    positives = train.observed[key]
    counts, mu, nom = budgets(key, positives, masks, cfg["gamma"])
    eps = cfg["epsilon"]

    def rng(stage):
        return rng_for(seed, stage, *key)

    g = proposal(train.n, key, method, working, dict(cfg, epsilon=0.0), rng(21))
    unif = DirectedUniform(train.n, *key)

    def delta(edges):
        return target.log_odds(key, edges) - scores(working.theta, edges, INNER)

    log_c, hhat, _ = calibration(g, delta, rng(22), cfg["preliminary"], 0.0)
    assert log_c is not None and hhat >= 0.01

    def log_h(edges):
        return np.minimum(0.0, log_c + delta(edges))

    raw_g = (1 - eps) * nom / hhat
    raw_u = eps * nom
    kept = []

    # Poisson envelopes across folds. Their maximum cancels separately in
    # each channel and the marginal law on a fold needs only the other count.
    def draw(component, raw, draw_stage, accept_stage, thin):
        upper = float(raw.max())
        r, coin = rng(draw_stage), rng(accept_stage)
        count = int(r.poisson(upper))
        pure = after = 0
        sum_h = 0.0
        for i in range(0, count, 65536):
            e = component.draw(r, min(65536, count - i))
            h = np.exp(log_h(e)) if thin else np.ones(len(e))
            assert np.isfinite(h).all()
            u = coin.random(len(e))
            ok = u < h * (raw[masks.fold(key, e)] / upper)
            pure += int((u < h).sum())
            sum_h += float(h.sum())
            after += int(ok.sum())
            kept.append(e[ok])
        return count, pure, after, sum_h

    ng, pg, ag, sg = draw(g, raw_g, 23, 24, True)
    nu, pu, au, su = draw(unif, raw_u, 26, 27, False)
    draws = np.concatenate(kept) if kept else np.empty((0, order(key)), np.int32)
    e, y = distinct_with_positives(positives, draws)
    np.testing.assert_array_equal(e[y], positives)
    fold = masks.fold(key, e)
    log_g = g.log_weight(e) - g.log_H
    lh = log_h(e)
    off = offset(log_g, lh, g.risk_size, nom[fold], eps, hhat)
    # Independent direct-probability check against the union of the two streams.
    lg = raw_g[fold] * np.exp(log_g) * np.exp(lh)
    lu = raw_u[fold] / float(g.risk_size)
    union = -np.expm1(-lg) + np.exp(-lg) * (-np.expm1(-lu))
    np.testing.assert_allclose(np.exp(-off), union, rtol=3e-12, atol=0.0)
    assert len(draws) == ag + au and pg >= ag and pu == nu and au <= pu
    info = dict(
        positive=len(positives),
        fold_counts=counts.tolist(),
        mu=mu.tolist(),
        nominal=nom.tolist(),
        raw=(raw_g + raw_u).tolist(),
        raw_g=raw_g.tolist(),
        raw_u=raw_u.tolist(),
        poisson_mean=float(raw_g.max() + raw_u.max()),
        raw_draws=ng + nu,
        training_draws=ng + nu,
        pure_draws=pg + pu,
        sum_h=sg + su,
        thinned_draws=len(draws),
        retained=len(e),
        negative_count=int((~y).sum()),
        log_C=log_c,
        preliminary_acceptance=hhat,
        design_acceptance=hhat,
        fallback=False,
        nodes=len(g.xi),
        offset_quantiles=np.quantile(off, [0, 0.5, 1]).tolist(),
        g_raw=ng,
        g_pure=pg,
        g_after=ag,
        g_sum_h=sg,
        u_raw=nu,
        u_after=au,
    )
    print(
        f"{key} guided {pg}/{ng} = {pg / max(1, ng):.4%}, calibration {hhat:.4%}, "
        f"kept G {ag}, U {au}, retained {len(y)}",
        flush=True,
    )
    return Layer(e, y, off), info
