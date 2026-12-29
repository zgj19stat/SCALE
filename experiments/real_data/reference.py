"""Small induced graphs, complete directed enumeration, and full-objective comparisons."""

from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np

from scale.domain import full_layer, lex_rank
from scale.tensor import Objective, risk_size

from .data import RealGraph, layer_name


def induced(graph, n):
    if not 4 <= n <= graph.n:
        raise ValueError("Invalid induced graph size")
    active_keys = [k for k in graph.keys if (max(k) <= 2 if graph.directed else k <= 4)]
    counts = np.zeros(graph.n, np.int64)
    for k in active_keys:
        counts += np.bincount(graph.observed[k].ravel() % graph.n, minlength=graph.n)
    # Graph registry is sorted by author_id. Ties retain registry order.
    chosen = np.argsort(-counts, kind="stable")[:n]
    index = np.full(graph.n, -1, np.int32)
    index[chosen] = np.arange(n, dtype=np.int32)
    observed = {}
    for k in active_keys:
        mapped = index[graph.observed[k] % graph.n]
        kept = mapped[(mapped >= 0).all(axis=1)].copy()
        if graph.directed:
            a, b = k
            kept[:, :a].sort(axis=1)
            kept[:, a:].sort(axis=1)
            kept[:, a:] += n
        else:
            kept.sort(axis=1)
        observed[k] = np.unique(kept, axis=0)
    return RealGraph(tuple(graph.authors[i] for i in chosen), graph.directed, observed)


def directed_full_layer(n, key, positive, batch_size=131072):
    a, b = key
    if risk_size(n, key) > 10_000_000:
        raise ValueError("Directed full enumeration is restricted to small references")
    width = comb(n - a, b)
    tails = np.array(list(combinations(range(n), a)), np.int32)
    heads = np.array(list(combinations(range(n - a), b)), np.int32)
    allowed = np.array([np.delete(np.arange(n, dtype=np.int32), t) for t in tails])
    t, h = positive[:, :a], positive[:, a:] - n
    local = h - (t[:, :, None] < h[:, None, :]).sum(axis=1).astype(np.int32)
    ranks = np.sort(lex_rank(t, n, a) * width + lex_rank(local, n - a, b))
    if len(ranks) != len(np.unique(ranks)):
        raise ValueError("Duplicate directed positive")

    def batches():
        total = len(tails) * width
        for start in range(0, total, batch_size):
            stop = min(start + batch_size, total)
            i, j = np.divmod(np.arange(start, stop), width)
            edges = np.column_stack((tails[i], allowed[i[:, None], heads[j]] + n))
            y = np.zeros(len(i), bool)
            left, right = np.searchsorted(ranks, [start, stop])
            y[ranks[left:right] - start] = True
            yield edges, y, np.zeros(len(y)), None

    return batches


def full_layers(graph):
    if sum(risk_size(graph.n, k) for k in graph.keys) > 10_000_000:
        raise ValueError("Refusing a large full likelihood")
    make = directed_full_layer if graph.directed else full_layer
    return {k: make(graph.n, k, graph.observed[k]) for k in graph.keys}


def compare_full(graph, estimates, cfg):
    layers = full_layers(graph)
    first = next(iter(estimates.values()))
    obj = Objective(graph.n, first.w.shape, layers, cfg["ridge"], cfg["layer_ridge"])
    losses = {name: obj(obj.pack(est))[0] for name, est in estimates.items()}
    refs = [
        name for name, e in estimates.items() if name.startswith("full-") and e.optimizer["converged"]
    ]
    if not refs or not sum(graph.counts.values()):
        return [
            dict(label=name, reference=None, full_loss=losses[name], status="no_valid_reference")
            for name in estimates
        ]
    label = min(refs, key=losses.get)
    ref = estimates[label]
    diff = {name: {} for name in estimates}
    den = {}
    for k, batches in layers.items():
        den[k] = 0.0
        for e, _, _, _ in batches():
            p = ref.predict(k, e)
            den[k] += float(p @ p)
            for name, est in estimates.items():
                d = est.predict(k, e) - p
                diff[name][k] = diff[name].get(k, 0.0) + float(d @ d)

    def ratio(a, b):
        return float(np.sqrt(a / b)) if b > 0 else None

    return [
        dict(
            label=name,
            reference=label,
            status="ok" if est.optimizer["converged"] else "check_optimizer",
            full_loss=losses[name],
            gap=losses[name] - losses[label],
            relative=ratio(sum(diff[name].values()), sum(den.values())),
            by_layer={layer_name(k): ratio(diff[name][k], v) for k, v in den.items()},
        )
        for name, est in estimates.items()
    ]


def evaluation_time(graph, layers, common, cfg):
    obj = Objective(graph.n, common.w.shape, layers, cfg["ridge"], cfg["layer_ridge"])
    x = obj.pack(common)
    times = []
    for _ in range(3):
        start = perf_counter()
        obj(x)
        times.append(perf_counter() - start)
    return float(np.median(times))
