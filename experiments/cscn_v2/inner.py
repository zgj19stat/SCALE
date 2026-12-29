"""Manuscript degree-adjusted inner-product target with fold budgets and no thinning."""

import json
from time import perf_counter
from unittest.mock import patch

import numpy as np

from experiments.real_data import design
from experiments.real_data.data import config
from experiments.real_data.fit import initialize
from experiments.real_data.reference import full_layers
from experiments.real_data.split import Masks
from experiments.real_data.storage import write_csv, write_json
from experiments.real_data.validation import toy
from scale.likelihood import INNER, Estimate, layer_loss, optimize
from scale.tensor import risk_size


def loss(est, layers, cfg):
    grad = np.zeros_like(est.theta)
    total = 0.5 * cfg["ridge"] * np.square(est.theta[:, 1:]).sum()
    for k, reader in layers.items():
        for e, y, off, w in reader():
            total += layer_loss(est.theta, est.beta[k], e, y, off, w, INNER, grad)[0]
    return float(total)


def fit_inner(g, masks, method, cfg, seed, start, *, paired):
    if g.directed or not paired or masks.fraction or method not in ("scale", "uniform", "full"):
        raise ValueError("Expected paired one-sided pilot")
    clock = perf_counter()
    initial, status = initialize(g, start)
    counts = g.counts
    masses = {k: max(1, c) for k, c in counts.items()}
    records, pilots, layers = [], [], {}
    previous = None

    def train(sub, steps, prev):
        return optimize(
            initial if prev is None else prev.theta,
            sub,
            counts,
            masses,
            previous=None if prev is None else prev.beta,
            steps=steps,
            balance_intercepts=True,
            ridge=cfg["ridge"],
            target=INNER,
        )

    if method == "full":
        layers = full_layers(g)
        records = [dict(key=str(k), positive=counts[k], retained=risk_size(g.n, k)) for k in g.keys]
    else:
        # Disable target-specific calibration entirely. q and both fold intensities
        # still pass through precisely the same sampler and inclusion offsets.
        with patch.object(design, "calibration", lambda *args: (None, 1.0, None)):
            for k in g.keys:
                if method == "scale" and k >= 3:
                    tick = perf_counter()
                    usable = {j: v for j, v in layers.items() if counts[j]}
                    steps = cfg["initial_steps"] if previous is None else cfg["refit_steps"]
                    previous = train(usable, steps, previous)
                    pilots.append(
                        dict(
                            through_order=k - 1,
                            working=previous.optimizer,
                            seconds=perf_counter() - tick,
                        )
                    )
                tick = perf_counter()
                layer, rec = design.sample_crossfit(g, k, masks, method, previous, None, cfg, seed)
                rec.update(
                    key=str(k), seconds=perf_counter() - tick, proposal="uniform" if k == 2 else method
                )
                assert rec["design_acceptance"] == 1.0 and not rec["fallback"]
                layers[k] = layer
                records.append(rec)
    tick = perf_counter()
    est = train(layers, cfg["final_steps"], None)
    end = perf_counter()
    common = Estimate(initial, {k: 0.0 for k in layers}, {})
    timings = []
    for _ in range(3):
        begin = perf_counter()
        loss(common, layers, cfg)
        timings.append(perf_counter() - begin)
    obj = loss(est, layers, cfg)
    np.testing.assert_allclose(obj, est.optimizer["objective"] * sum(masses.values()), atol=1e-6)
    return (
        est,
        dict(
            seconds=end - clock,
            final_seconds=end - tick,
            common_eval_seconds=float(np.median(timings)),
            initialization=status,
            seed=seed,
            start=start,
            method=method,
            optimizer=est.optimizer,
            layers=records,
            pilots=pilots,
        ),
        layers,
    )


def warm_inner():
    start = perf_counter()
    cfg = dict(config(), initial_steps=3, refit_steps=3, final_steps=3)
    for method in ("scale", "uniform", "full"):
        fit_inner(toy(False, 8), Masks(41, 42), method, cfg, 11, 13, paired=True)
    return perf_counter() - start


def save_inner(out, est, report, layers):
    write_json(out / "fit.json", report)
    write_csv(out / "layers.csv", report["layers"])
    write_csv(out / "pilots.csv", report["pilots"])
    np.savez_compressed(
        out / "estimate.npz", theta=est.theta, **{str(k): v for k, v in est.beta.items()}
    )
    for k, v in layers.items():
        if isinstance(v, design.Layer):
            np.savez_compressed(out / f"layer-{k}.npz", edges=v.edges, y=v.y, offset=v.offset)


def load_inner(path):
    with np.load(path / "estimate.npz", allow_pickle=False) as z:
        report = json.loads((path / "fit.json").read_text())
        return Estimate(
            z["theta"], {int(k): float(z[k]) for k in z.files if k != "theta"}, report["optimizer"]
        ), report
