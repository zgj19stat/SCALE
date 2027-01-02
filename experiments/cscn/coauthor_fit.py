"""Fits of the coauthorship hypergraph, on all data or on the training part of a held-out split, with the held-
out loss.

python -m experiments.cscn.coauthor_fit full scale [--start 0]
python -m experiments.cscn.coauthor_fit 4101 scale uniform orderwise degree [--gamma 4]

  scale      SCALE (`scale/direct.py`): the sums over all possible teams are computed
  uniform    uniform sampling with offsets
  orderwise  order-by-order sampling: teams of two uniformly, order m from a fit to the lower orders
  degree     SCALE with all positions at zero, so that only degree parameters and intercepts are fitted
  nesting    SCALE with nesting effects: the log odds of a possible team of order m inside a present team of a higher order
             increase by delta_m. In a split, only training teams count as present.
  nesting-degree  the same with all positions at zero
All methods share the ridge penalties, the optimizer, its tolerances and the starting value. The sampled likelihoods make on
average gamma draws per present team of the order. Start 0 is the perturbed spectral start with seed 6101, start k uses 6101 + k.

The held-out loss adds the present test teams exactly and one tenth of the sum over all possible teams,
since a hash holds out each possible team with probability 0.1. `loss` uses intercepts that reproduce the
training count of each order at the fitted vertex parameters, for every method. `own` uses the intercepts of
the fit.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import argparse, csv, json
from math import comb, exp, log
from time import perf_counter

import numpy as np

from experiments.cscn import graphs
from scale.design import ProductProposal, sample
from scale.direct import HEAVY, Series, fit
from scale.generate import rng_for
from scale.heavy import above, edge_scores
from scale.kernels import fast_loss
from scale.nested import inside, member
from scale.fit import PILOT_STEPS
from scale.likelihood import INNER, scores
from scale.sampling import UniformEdges

RIDGE = dict(ridge_z=1.0, ridge_a=1.0)
PLAN = dict(steps=4680, later=(40, 80, 150, 400, 1000, 3000))


def fit_sampled(observed, n, init, seed, gamma, *, guided, mask=None, fraction=1.0):
    """Uniform or order-by-order sampling. Draws that fall in the held-out region are discarded."""
    started = perf_counter()
    sampled, start, _drawn = {}, {}, 0
    theta = init

    def draw(m, theta):
        q = (
            ProductProposal(theta[:, 0], theta[:, 1:], m, rng_for(seed, 21, m), h=m, count=144)
            if guided and m > 2
            else UniformEdges(n, m)
        )
        E, y, o, _, _ = sample(q, observed[m], gamma * len(observed[m]) / fraction, rng_for(seed, 23, m))
        keep = y | ~mask.test(m, E.astype(np.int32)) if mask is not None else np.ones(len(E), bool)
        sampled[m] = E[keep], y[keep], o[keep]
        rate = (len(observed[m]) + 0.5) / (fraction * comb(n, m) + 1)
        start[m] = log(rate / (1 - rate))

    def refit(theta, steps):
        t, b, i = fit(
            {},
            n,
            theta,
            sampled=sampled,
            loss=fast_loss,
            beta0=start,
            early=(),
            later=(steps,),
            steps=steps,
            **RIDGE,
        )
        start.update(b)
        return t, b, i

    for m in sorted(observed):
        if guided and m >= 3:
            theta, _, _ = refit(theta, PILOT_STEPS if m == 3 else 30)
        draw(m, theta)
    prepared = perf_counter() - started
    theta, beta, info = refit(theta if guided else init, PLAN["steps"])
    return (
        theta,
        beta,
        info
        | dict(
            seconds=perf_counter() - started,
            preparation=prepared,
            retained=int(sum(len(v[1]) for v in sampled.values())),
        ),
    )


def pair_sums(theta, count, block=2000):
    """`sums` for teams of two by direct summation, for fits whose odds are too large for the series."""
    a, z = theta[:, 0], theta[:, 1:] / (theta.shape[1] - 1) ** 0.25  # inner products of z carry the coefficient c_2
    n = len(a)
    b = log(count / exp(np.logaddexp.reduce(a) * 2 - log(2)))
    for _ in range(100):
        total = expected = slope = 0.0
        for i in range(0, n, block):
            s = b + a[i : i + block, None] + a[i:] + z[i : i + block] @ z[i:].T
            s = s[np.triu(np.ones(s.shape, bool), 1)]
            p = 1 / (1 + np.exp(-s))
            total, expected, slope = total + np.logaddexp(0, s).sum(), expected + p.sum(), slope + (p * (1 - p)).sum()
        step = (count - expected) / slope
        if abs(step) < 1e-9:
            return b, float(total)
        b += float(np.clip(step, -1, 1))
    raise FloatingPointError("no intercept for the teams of two")


def sums(theta, m, count, beta=None, nested=None, delta=0.0):
    """Sum of log(1 + odds) over all possible teams of order m, with the intercept that gives `count` expected teams or a given one.
    `delta` adds to the log odds of the teams in `nested`."""
    n, r = theta.shape[0], theta.shape[1] - 1
    S = Series(n, r, m, count, 1.25, 1e-8, 5.0, 0.1, 1.0, nested=nested)
    S.terms, S.delta = 3, delta
    S.select(theta)
    try:
        b, total, _ = S.absent(theta)
    except FloatingPointError:
        b, total = pair_sums(theta, count) if m == 2 and nested is None else (np.nan, np.nan)
    if beta is None:
        return b, total
    try:
        E = above(theta, m, 1.0, log(HEAVY) - beta)
    except MemoryError:  # millions of possible teams with large odds
        return beta, np.nan
    logZ = [L.value(theta)[0] for L in S.layers]
    out = sum((-1) ** q * exp((q + 1) * beta + z) / (q + 1) for q, z in enumerate(logZ))
    if len(E):
        s = np.empty(len(E))
        edge_scores(theta, E, 1.0, s)
        u = np.exp(beta + s)
        out += float((np.log1p(u) - u + 0.5 * u * u - u**3 / 3).sum())
    if nested is not None:
        s = beta + scores(theta, nested, INNER)
        out += float((np.logaddexp(0, s + delta) - np.logaddexp(0, s)).sum())
    return beta, out


def held_out(theta, beta, train, test, nested={}, delta={}):
    rows = []
    for m in sorted(train):
        N, s = len(train[m]), scores(theta, test[m], INNER)
        extra = (nested[m], delta[m]) if m in nested else ()
        if extra:
            s = s + delta[m] * member(test[m], nested[m])
        q = N / (0.9 * comb(len(theta), m))
        row = dict(order=m, test=len(test[m]))
        for name, b, total in (
            ("loss", *sums(theta, m, N / 0.9, None, *extra)),
            ("own", *sums(theta, m, N / 0.9, beta[m], *extra)),
        ):
            row[name] = 0.1 * total - float((b + s).sum())
            row[name + "_expected"] = np.nan if name == "loss" else float(b)
        row["constant"] = -len(test[m]) * log(q) + 0.1 * comb(len(theta), m) * q
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("methods", nargs="+")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--gamma", type=float, default=4.0)
    a = p.parse_args()
    graph = graphs.source("C")
    n = graph.n
    test = mask = None
    fraction = 1.0
    if a.data != "full":
        mask, graph, test = graphs.split("C", int(a.data))
        fraction = 0.9
    init = graphs.initialize(graph, graphs.START + a.start)
    observed = graph.observed
    few = {k: np.unique(v[:40] % 60, axis=0) for k, v in observed.items()}
    few = {k: np.array([e for e in v if len(set(e)) == k], np.int32) for k, v in few.items()}
    few = {k: v for k, v in few.items() if len(v)}
    fit(few, 60, init[:60].copy(), exact_limit=0, terms=3, steps=2, early=(1,), later=(1,), **RIDGE)
    fit_sampled(few, 60, init[:60].copy(), 1, 4.0, guided=True)  # compilation, outside the clock
    for method in a.methods:
        nested = {}
        if method in ("scale", "degree", "nesting", "nesting-degree"):
            x = init.copy()
            if method.endswith("degree"):
                x[:, 1:] = 0.0
            started = perf_counter()
            if method.startswith("nesting"):
                nested = inside(observed)
            listing = perf_counter() - started
            theta, beta, info = fit(observed, n, x, nested=nested, fraction=fraction, **RIDGE, **PLAN)
            info["seconds"] += listing
        else:
            theta, beta, info = fit_sampled(
                observed,
                n,
                init,
                graphs.SEED,
                a.gamma,
                guided=method == "orderwise",
                mask=mask,
                fraction=fraction,
            )
        name = graphs.OUT / f"coauthor-{a.data}-{method}-{a.start}-{a.gamma:g}"
        keys = sorted(beta)
        info["penalized"] = info["objective"] * sum(map(len, observed.values()))
        np.savez(
            str(name) + ".npz",
            theta=theta,
            beta=np.array([beta[k] for k in keys]),
            keys=np.array(keys),
            info=json.dumps(info, default=str),
        )
        line = {
            k: info[k]
            for k in ("seconds", "iterations", "converged", "penalized", "preparation", "retained")
            if k in info
        }
        if test is not None:
            rows = held_out(theta, beta, observed, test, nested, info.get("delta", {}))
            with open(str(name) + ".csv", "w", newline="") as f:
                c = csv.DictWriter(f, rows[0])
                c.writeheader()
                c.writerows(rows)
            line |= {k: round(sum(r[k] for r in rows), 1) for k in ("loss", "own", "constant", "test")}
        else:
            total = 0.0
            for k in keys:
                extra = (nested[k], info["delta"][k]) if k in nested else ()
                b, v = sums(theta, k, len(observed[k]), None, *extra)
                total += v - float((b + scores(theta, observed[k], INNER)).sum())
                if extra:
                    total -= extra[1] * member(observed[k], nested[k]).sum()
            line["full_loss"] = total + 0.5 * float((theta**2).sum())
        print(a.data, method, a.start, json.dumps(line, default=str), flush=True)


if __name__ == "__main__":
    main()
