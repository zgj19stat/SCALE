"""Total-order pilot schedule. Only training responses enter this module."""

from time import perf_counter

import numpy as np
import psutil

from scale import tensor
from scale.generate import rng_for
from scale.likelihood import INNER, spectral
from scale.likelihood import optimize as optimize_inner

from .data import layer_name
from .design import sample_crossfit
from .reference import evaluation_time, full_layers


def initialize(graph, seed):
    size = graph.n * (1 + graph.directed)
    base = graph.observed[graph.keys[0]]
    rng = rng_for(seed, 20)
    status = "spectral"
    if base.shape[1] != 2:
        raise ValueError("Need the dyadic layer")
    arr = None
    if len(base) >= 2:
        try:
            arr = spectral(size, base, 2, rng)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            status = "spectral_failure"
    if arr is None or not np.isfinite(arr).all() or np.linalg.matrix_rank(arr[:, 1:]) < 2:
        status = "perturbation"
        arr = np.column_stack((np.zeros(size), rng.normal(0.0, 0.3, (size, 2))))
    # A small independent perturbation separates starts, including isolated vertices.
    arr[:, 1:] = np.clip(arr[:, 1:], -2.0, 2.0) + rng_for(seed, 25).normal(0.0, 0.05, (size, 2))
    return arr, status


def fit_real(train, masks, method, cfg, seed, start_seed, *, paired=False, reverse=False):
    if method not in ("scale", "uniform", "full") or (method == "full" and masks.fraction):
        raise ValueError("Invalid design")
    if cfg["rank"] != 2 or cfg["gamma"] <= 0:
        raise ValueError("Expected rank two and a positive budget")
    if any(masks.test(k, e).any() for k, e in train.observed.items()):
        raise ValueError("Training graph contains test edges")
    clock = perf_counter()
    initial, init = initialize(train, start_seed)
    w0 = np.ascontiguousarray(initial[:, 1:])
    layers, records, pilots = {}, [], []
    counts = train.counts
    working = target = None
    process = psutil.Process()
    t = 1.0 - masks.fraction

    def target_fit(subset, previous, steps):
        w = previous.w if previous is not None else w0
        return tensor.optimize(train.n, w, subset, counts, cfg, steps, t=t, previous=previous)

    def update(upto, steps):
        nonlocal working, target
        before = perf_counter()
        usable = {k: v for k, v in layers.items() if counts[k]}
        if usable and method == "scale":
            working = optimize_inner(
                initial if working is None else working.theta,
                usable,
                counts,
                {k: max(1, counts[k]) for k in usable},
                previous=None if working is None else working.beta,
                steps=steps,
                target=INNER,
                directed=train.directed,
                balance_intercepts=True,
                ridge=cfg["ridge"],
            )
            if not np.all(np.isfinite(working.theta)):
                raise ArithmeticError("Invalid working pilot")
        target = target_fit(layers, target, steps)
        pilots.append(
            dict(
                through_order=upto,
                keys=[layer_name(k) for k in layers],
                seconds=perf_counter() - before,
                target=target.optimizer,
                working=working.optimizer if working is not None else None,
            )
        )

    if method == "full":
        layers = full_layers(train)
        records = [
            dict(key=layer_name(k), positive=counts[k], retained=tensor.risk_size(train.n, k))
            for k in train.keys
        ]
    else:
        totals = sorted(set(map(tensor.order, train.keys)))
        for m in totals:
            if m >= 4 and method == "scale":
                update(m - 1, cfg["refit_steps"])
            keys = [k for k in train.keys if tensor.order(k) == m]
            new = {}
            for k in reversed(keys) if reverse else keys:
                before = perf_counter()
                choice = "uniform" if method == "scale" and working is None else method
                layer, rec = sample_crossfit(train, k, masks, choice, working, target, cfg, seed)
                rec.update(
                    key=layer_name(k),
                    seconds=perf_counter() - before,
                    rss=process.memory_info().rss,
                    proposal="uniform" if m == 2 else choice,
                )
                records.append(rec)
                new[k] = layer
            layers.update({k: new[k] for k in keys})
            if m == 2 and (method == "scale" or not paired):
                update(2, cfg["initial_steps"])
    final = perf_counter()
    result = target_fit(layers, None if paired else target, cfg["final_steps"])
    stop = perf_counter()
    details = dict(
        seconds=stop - clock,
        final_seconds=stop - final,
        initialization=init,
        seed=seed,
        start=start_seed,
        method=method,
        optimizer=result.optimizer,
        layers=records,
        pilots=pilots,
    )
    if method == "full" or (paired and not masks.fraction):
        common = tensor.TensorEstimate(train.n, w0, np.zeros(len(result.beta)), {}, {})
        details["common_eval_seconds"] = evaluation_time(train, layers, common, cfg)
    stats = {}
    for k, e in train.observed.items():
        if len(e):
            s = tensor.tensor_scores(result.w, e)
            stats[layer_name(k)] = dict(
                scores=np.quantile(s, [0.01, 0.5, 0.99]).tolist(),
                near_zero=float(np.mean(np.abs(s) < 1e-8)),
                saturated=float(np.mean(np.abs(s) > 25)),
            )
    details["positive_diagnostics"] = stats
    return result, details, layers
