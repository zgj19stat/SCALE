"""Difference sampling for the citation hypergraph, on all data or on the training part of a held-out split.

python -m experiments.cscn.citation_fit full [--start 0] [--gamma 4]
python -m experiments.cscn.citation_fit 4101 [--start 0] [--gamma 4]
python -m experiments.cscn.citation_fit 4101 --uniform [--gamma 4]

With --uniform the absent hyperedges are drawn with equal probabilities and enter the likelihood with
offsets. The penalties, the optimizer, its tolerances and the starting value are the same.

All starting positions are positive, so that the products of the present hyperedges can be positive for
every pair of sizes, odd and even, at once. Start 0 takes the absolute values of a perturbed spectral
embedding, any other number draws |N(0.3, 0.2^2)|. The fits go to the folder named by SCALE_OUTPUT. Each
file holds the positions of the cited roles (rows 0..n-1) and citing roles (n..2n-1), the intercept
coefficients, the time and, for a split, the held-out loss by pair of sizes.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import argparse, csv, json
from math import log
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from experiments.cscn import graphs
from scale import difference_tensor as T
from scale.design import sample
from scale.directed import DirectedUniform
from scale.generate import rng_for
from scale.tensor import Objective, TensorEstimate, features, risk_size


def intercepts(n, keys, beta, d):
    return np.array([features(k) @ beta + v - log(risk_size(n, k)) for k, v in zip(keys, d)])


def normalizer(n, w, b, observed, gamma, seed, mellin):
    """sum_e log(1 + odds_e) by pair of sizes from new draws, with its standard error over eight independent parts."""
    proposal = T.CrossProposal(w, max(k[0] for k in observed), max(k[1] for k in observed))
    parts = []
    for part in range(8):
        o = T.DifferenceObjective(
            n,
            w.shape[1],
            observed,
            T.make_draws(proposal, observed, gamma / 8, seed, 80 + part),
            1.0,
            1.0,
            mellin,
        )
        _, sampled, _, _ = o.normalizer(w, b, True)
        parts.append(o.known(w, np.zeros(len(b)), np.zeros_like(w))[1] / (1 + np.exp(-b)) + sampled)
    parts = np.array(parts)
    return parts.mean(0), parts.std(0, ddof=1) / 8**0.5


def fit_uniform(observed, n, w0, seed, gamma, mask=None, fraction=1.0, steps=6000):
    """Uniform sampling with offsets. Draws that fall in the held-out region are discarded."""
    clock = perf_counter()
    keys = sorted(observed)
    layers = {}
    degree = sum(np.bincount(E.ravel(), minlength=2 * n) for E in observed.values())
    mean = degree.mean() + 1
    total = sum(map(len, observed.values()))
    for k in keys:
        E, y, o, _, _ = sample(
            DirectedUniform(n, *k), observed[k], gamma * len(observed[k]) / fraction, rng_for(seed, 23, *k)
        )
        keep = y | ~mask.test(k, E.astype(np.int32)) if mask is not None else np.ones(len(E), bool)
        layers[k] = (lambda batch: lambda: (batch,))(
            (np.ascontiguousarray(E[keep], np.int32), y[keep], o[keep], None)
        )
    o = Objective(n, w0.shape, layers, 1.0, 1.0)
    drawn = perf_counter() - clock
    counts = np.array([len(observed[k]) for k in o.keys])
    d = np.log(2 * counts / fraction)
    beta = np.zeros(o.xmat.shape[1])
    beta[0] = d.mean()
    x = np.r_[w0.ravel(), beta, d - beta[0]]
    limit = np.r_[np.full(o.dim, 6.0), np.full(len(x) - o.dim, 120.0)]
    unit = np.r_[
        np.repeat(np.sqrt((degree + 1) / mean), w0.shape[1]),
        np.sqrt(np.maximum(1.0, np.r_[np.square(o.xmat).T @ counts, counts] / mean)),
    ]

    def scaled(v):
        f, g = o(v / unit)
        return f / total, g / unit / total

    res = minimize(
        scaled,
        np.clip(x, -limit, limit) * unit,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-limit * unit, limit * unit)),
        options=dict(maxiter=steps, maxfun=10**6, ftol=1e-10, gtol=3e-6, maxls=40),
    )
    w, beta, d = o.unpack(res.x / unit)
    info = dict(
        seconds=perf_counter() - clock,
        preparation=drawn,
        converged=bool(res.success),
        iterations=int(res.nit),
        objective=float(res.fun * total),
        bounds_hit=int((np.abs(w) > 6 - 1e-9).sum()),
        retained=int(sum(len(layers[k]()[0][1]) for k in keys)),
    )
    return TensorEstimate(n, w.copy(), beta, dict(zip(o.keys, d)), info), info, o


def loss(n, w, b, keys, test, total, fraction=0.1):
    """Held-out loss by pair of sizes: present test hyperedges exactly, all test cells as a share `fraction` of the total."""
    out = []
    empty = np.empty(0)
    M = np.zeros(2)
    for i, k in enumerate(keys):
        E = np.ascontiguousarray(test.get(k, np.empty((0, sum(k)))), np.int32)
        v, _ = T._layer(
            w, 1 / (1 + np.exp(-b[i])), E, empty, M, M, 0.0, 1.0, True, np.zeros_like(w), np.zeros(3)
        )
        out.append(v + fraction * total[i])
    return np.array(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--uniform", action="store_true")
    a = parser.parse_args()
    graph = graphs.source("D")
    test = mask = None
    fraction = 1.0
    if a.data != "full":
        mask, graph, test = graphs.split("D", int(a.data))
        fraction = 0.9
    w0 = np.abs(graphs.initialize(graph)[:, 1:])
    if a.start:
        w0 = np.abs(np.random.default_rng(a.start).normal(0.3, 0.2, w0.shape))
    observed = graph.observed
    mellin = T.Mellin()
    warm = {k: v[:50] for k, v in observed.items()}
    T.fit_tensor(warm, graph.n, w0, 1, 1.0, first=1, steps=1, mellin=mellin)  # compilation, outside the clock
    if a.uniform:
        fit_uniform(warm, graph.n, w0, 1, 1.0, steps=1)
        e, info, o = fit_uniform(observed, graph.n, w0, graphs.SEED, a.gamma, mask, fraction, a.steps)
    else:
        e, info, o = T.fit_tensor(
            observed,
            graph.n,
            w0,
            graphs.SEED,
            a.gamma,
            steps=a.steps,
            mellin=mellin,
            fraction=fraction,
            verbose=True,
        )
    keys = o.keys
    d = np.array([e.deviations[k] for k in keys])
    b = intercepts(graph.n, keys, e.beta, d)
    total, se = normalizer(graph.n, e.w, b, observed, 16.0, 9, mellin)
    info["expected_over_observed"] = float(fraction * total.sum() / sum(map(len, observed.values())))
    name = graphs.OUT / f"citation-{a.data}{'-uniform' if a.uniform else ''}-{a.start}-{a.gamma:g}"
    np.savez(
        str(name) + ".npz",
        w=e.w,
        beta=e.beta,
        d=d,
        intercepts=b,
        keys=np.array(keys),
        info=json.dumps(info, default=float),
    )
    if test is not None:
        test = {k: np.asarray(v) for k, v in test.items()}
        own = loss(graph.n, e.w, b, keys, test, total)
        rows = []
        # `loss` uses intercepts that reproduce the training counts at the fitted positions, `own` those of the fit.
        counts = np.array([len(observed[k]) for k in keys]) / 0.9
        matched = loss(graph.n, e.w, b + np.log(counts / total), keys, test, counts)
        for i, k in enumerate(keys):
            m = len(test.get(k, ()))
            p = len(observed[k]) / (0.9 * risk_size(graph.n, k))
            rows.append(
                dict(
                    tail=k[0],
                    head=k[1],
                    test=m,
                    loss=matched[i],
                    own=own[i],
                    error=0.1 * se[i],
                    constant=-m * log(p) + 0.1 * risk_size(graph.n, k) * p,
                )
            )
        with open(str(name) + ".csv", "w", newline="") as f:
            c = csv.DictWriter(f, rows[0])
            c.writeheader()
            c.writerows(rows)
        print(
            "held-out loss",
            sum(r["loss"] for r in rows),
            "own intercepts",
            sum(r["own"] for r in rows),
            "constant probabilities",
            sum(r["constant"] for r in rows),
            "hyperedges",
            sum(r["test"] for r in rows),
            flush=True,
        )
    print(json.dumps({k: v for k, v in info.items() if k != "trace"}, default=float), flush=True)


if __name__ == "__main__":
    main()
