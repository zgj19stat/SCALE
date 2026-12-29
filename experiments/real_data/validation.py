"""Small synthetic numerical checks. No access to CSCN, training artifacts or experiment drivers."""

import argparse
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from scale.likelihood import INNER, scores
from scale.tensor import Objective, log_odds, order, tensor_scores

from .data import RealGraph, config
from .design import Layer, calibration, compute_offset, proposal
from .fit import fit_real
from .reference import compare_full, full_layers
from .split import Masks
from .storage import write_json


def domain(n, key):
    if isinstance(key, tuple):
        a, b = key
        return np.array(
            [
                t + tuple(i + n for i in h)
                for t in combinations(range(n), a)
                for h in combinations([i for i in range(n) if i not in t], b)
            ],
            np.int32,
        )
    return np.array(list(combinations(range(n), key)), np.int32)


def toy(directed, n=10):
    rng = np.random.default_rng(313 + int(directed))
    keys = [(a, b) for a in (1, 2) for b in (1, 2)] if directed else [2, 3, 4]
    observed = {}
    for k in keys:
        edges = domain(n, k)
        x = edges % n < n // 2
        similar = np.all(x == x[:, 0:1], axis=1)
        observed[k] = edges[rng.random(len(edges)) < np.where(similar, 0.74, 0.04)]
    return RealGraph(tuple(f"i{i:02}" for i in range(n)), directed, observed)


def check_kernel(keys):
    n = 12
    rng = np.random.default_rng(112)
    w = rng.normal(0, 1.2, (n * (1 + isinstance(keys[0], tuple)), 2))
    w[0, 0] = w[1, 1] = w[2, 1] = 0.0
    layers = {}
    score_error = 0.0
    for k in keys:
        rows = []
        for _ in range(15):
            e = rng.choice(n, order(k), replace=False).astype(np.int32)
            if isinstance(k, tuple):
                e[k[0] :] += n
            rows.append(sorted(e))
        edges = np.array(rows, dtype=np.int32)
        layers[k] = Layer(edges, rng.random(len(edges)) < 0.4, rng.normal(2, 2, len(edges)))
        independent = np.prod(w[edges], axis=1).sum(1) / sqrt(order(k))
        score_error = max(score_error, float(abs(tensor_scores(w, edges) - independent).max()))
    obj = Objective(n, w.shape, layers, 0.37, 0.41)
    point = np.r_[w.ravel(), rng.normal(size=obj.xmat.shape[1] + len(keys))]

    def oracle(x):
        z, beta, d = obj.unpack(x)
        total = 0.5 * (0.37 * (z * z).sum() + 0.41 * (beta[1:] @ beta[1:] + d @ d))
        for j, layer in enumerate(layers.values()):
            f = np.prod(z[layer.edges], axis=1).sum(1) / sqrt(layer.edges.shape[1])
            p = expit(obj.xmat[j] @ beta + d[j] - obj.log_n[j]) * expit(f)
            eta = np.log(p) - np.log1p(-p) + layer.offset
            total += np.logaddexp(0.0, np.where(layer.y, -eta, eta)).sum()
        return total

    loss, g = obj(point)
    eye = np.eye(len(point)) * 1e-5
    numerical = np.array([(oracle(point + v) - oracle(point - v)) / 2e-5 for v in eye])
    return dict(
        score=score_error,
        loss=abs(float(loss - oracle(point))),
        gradient=float(np.max(abs(g - numerical) / np.maximum(1.0, abs(numerical)))),
    )


def check_design(key):
    from types import SimpleNamespace

    rng = np.random.default_rng(753)
    n = 11
    directed = isinstance(key, tuple)
    theta = rng.normal(0, 0.28, (n * (1 + directed), 3))
    q = proposal(n, key, "scale", SimpleNamespace(theta=theta), config(), rng)
    edges = domain(n, key)
    # Explicit finite-node sum and exhaustive normalization, independent of the suffix recursion.
    logw = logsumexp(np.log(q.xi)[:, None] + q.log_a[:, edges].sum(axis=2), axis=0)
    expected = 0.2 / len(edges) + 0.8 * np.exp(logw - logsumexp(logw))

    def delta(e):
        return log_odds(-3.0, tensor_scores(theta[:, 1:], e)) - scores(theta, e, INNER)

    log_c, hbar, _ = calibration(q, delta, np.random.default_rng(77), 400, 0.0)
    ratios = np.exp(delta(q.draw(np.random.default_rng(77), 400)))
    quant = np.quantile(ratios, 0.99)
    h = np.minimum(1.0, np.exp(delta(edges)) / quant)
    f = Masks(10, 20).fold(key, edges)
    raw = np.array([19.0, 43.0])[f] / hbar
    prob = q.probabilities(edges)
    offsets = compute_offset(prob, raw, np.minimum(0.0, log_c + delta(edges)))
    brute = -np.expm1(-raw * expected * h)
    return dict(
        mass=abs(float(prob.sum() - 1)),
        q=float(abs(prob - expected).max()),
        hbar=abs(float(hbar - np.minimum(1.0, ratios / quant).mean())),
        inclusion=float(abs(np.exp(-offsets) - brute).max()),
    )


def validate():
    result = {}
    for directed in (False, True):
        g = toy(directed)
        keys = [(1, 1), (2, 1), (5, 5)] if directed else [2, 3, 9]
        numeric = check_kernel(keys)
        design = check_design((2, 3) if directed else 5)
        full = full_layers(g)
        total = 0
        for k, factory in full.items():
            batches = list(factory())
            e = np.vstack([b[0] for b in batches])
            y = np.concatenate([b[1] for b in batches])
            np.testing.assert_array_equal(e, domain(g.n, k))
            np.testing.assert_array_equal(e[y], g.observed[k])
            total += len(e)
        if (
            numeric["score"] > 1e-10
            or numeric["loss"] > 1e-9
            or numeric["gradient"] > 1e-5
            or max(design.values()) > 1e-10
        ):
            raise AssertionError((numeric, design))
        experiments = {}
        for setting, overrides in [
            ("default", {}),
            ("near_census", dict(gamma=2048.0, gtol=1e-8, ftol=1e-13)),
            ("low_ridge_stress", dict(grid=4, preliminary=600, ridge=0.15, gtol=1e-7, ftol=1e-12)),
        ]:
            cfg = dict(config(), **overrides)
            fits, receipts = {}, {}
            methods = ["full", "uniform", "scale"]
            if setting == "default":
                methods.append("scale_no_fallback")
            for label in methods:
                method = label.split("_")[0]
                params = dict(cfg, min_accept=0.0) if label == "scale_no_fallback" else cfg
                estimate, details, layers = fit_real(
                    g, Masks(301, 303), method, params, 405, 601, paired=True
                )
                fits[label + "-0"] = estimate
                receipts[label] = dict(
                    retained=sum(row["retained"] for row in details["layers"]),
                    max_offset=max((float(layer.offset.max()) for layer in layers.values()), default=0.0)
                    if method != "full"
                    else 0.0,
                    fallback=[row["key"] for row in details["layers"] if row.get("fallback")],
                    preliminary={
                        row["key"]: row["preliminary_acceptance"]
                        for row in details["layers"]
                        if row.get("preliminary_acceptance") is not None
                    },
                )
            if not all(e.optimizer["converged"] for e in fits.values()):
                raise AssertionError({k: e.optimizer for k, e in fits.items()})
            comparisons = compare_full(g, fits, cfg)
            if setting == "near_census":
                if any(row["retained"] != total for row in receipts.values()) or any(
                    row["relative"] > 1e-4 or abs(row["gap"]) > 1e-6 for row in comparisons
                ):
                    raise AssertionError((receipts, comparisons))
            experiments[setting] = dict(
                overrides=overrides,
                receipts=receipts,
                optimizers={k: e.optimizer for k, e in fits.items()},
                comparison=comparisons,
            )
        result["D" if directed else "C"] = dict(
            n=g.n,
            positives=sum(g.counts.values()),
            candidates=total,
            kernel=numeric,
            design=design,
            scenarios=experiments,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        checks = validate()
    write_json(args.output, checks)
    for name, r in checks.items():
        print(name, r["candidates"], r["kernel"], r["design"])
