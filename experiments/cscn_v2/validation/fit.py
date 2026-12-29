"""Train both D.7 designs on one split, using the same pilots and solvers as D.2."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.real_data import design, fit, storage
from experiments.real_data.split import Masks
from scale import balanced, tensor
from .. import check, inner, run
from .. import design as guided
from .split import METHODS

_sample = design.sample_crossfit


def training_sampler(mask):
    plain = Masks(mask.inner_seed, mask.outer_seed)

    def sample(train, key, unused, method, working, target, cfg, seed):
        positives = train.observed[key]
        if mask.test(key, positives).any():
            raise ValueError("Held-out response passed to pilot")
        if not train.directed or method == "uniform":
            layer, info = _sample(train, key, mask, method, working, target, cfg, seed)
        else:
            # Restrict the superposed point process after correcting both fold
            # budgets for exposure. The intensity on training cells is unchanged.
            def budgets(k, edges, unused_mask, gamma):
                return design.budgets(k, edges, mask, gamma)

            with patch.object(guided, "budgets", budgets):
                layer, info = guided.sample(train, key, plain, method, working, target, cfg, seed)
            keep = ~mask.test(key, layer.edges)
            layer = design.Layer(layer.edges[keep], layer.y[keep], layer.offset[keep])
            info.update(removed_test=int((~keep).sum()), retained=len(layer.y),
                        negative_count=int((~layer.y).sum()),
                        offset_quantiles=np.quantile(layer.offset, [0, .5, 1]).tolist())
            info["pre_mask_draws"] = info.pop("training_draws")
        np.testing.assert_array_equal(layer.edges[layer.y], positives)
        np.testing.assert_allclose(info["nominal"], design.budgets(key, positives, mask, cfg["gamma"])[2])
        if mask.test(key, layer.edges).any():
            raise ValueError("Test cell in a sampled training layer")
        return layer, info
    return sample


def train_one(train, mask, method, cfg, tmp):
    directed = train.directed
    runner = fit.fit_real if directed else inner.fit_inner
    save = storage.save_fit if directed else inner.save_inner
    # fit_inner expects a full working space. Its sampler applies the test mask.
    scope = mask if directed else Masks(mask.inner_seed, mask.outer_seed)
    original = balanced.solve

    def record(fun, x0, bounds, options, scales, callback=None):
        if options["maxiter"] == cfg["final_steps"]:
            (tmp / "initial.sha256").write_text(sha256(x0.tobytes()).hexdigest())
        return original(fun, x0, bounds, options, scales, callback)

    with patch.object(fit if directed else design, "sample_crossfit", training_sampler(mask)), \
         patch.object(tensor if directed else balanced, "solve", record):
        estimate, report, layers = runner(train, scope, method, cfg, run.SEED, run.START, paired=True)
    save(tmp, estimate, report, layers)


def fit_pair(train, held, mask, root):
    """One process per split. Reuse the D.2 continuation on the same fixed sample."""
    kind = "D" if train.directed else "C"
    cfg = dict(run.CFG, outer_seed=mask.outer_seed, test_fraction=mask.fraction)
    sources = run.sources()
    for file in [Path(__file__), Path(__file__).with_name("split.py"), Path(check.__file__),
                 Path(check.__file__).with_name("local.py")]:
        sources[str(file.relative_to(run.data.ROOT))] = run.digest(file)
    start_hashes = set()
    fits, samples, reports = {}, {}, []
    for method in METHODS:
        dest = root / method
        meta = dict(version="V2", method=method, config=cfg, seed=run.SEED, start=run.START,
                    graph=train.summary(), test_count=sum(map(len, held.values())),
                    prepared=run.digest(run.OUT / "prepared/complete"), sources=sources)
        with storage.job(dest, meta) as tmp:
            if tmp is not None:
                train_one(train, mask, method, cfg, tmp)
        start_hashes.add((dest / "initial.sha256").read_text())
        layers = check.inputs(train, dest)
        if any(mask.test(k, layer.edges).any() for k, layer in layers.items()):
            raise ValueError("Test cell in fixed sample")
        # The fixed-sample checks must see only this training graph and its jobs.
        with patch.object(check, "folder", lambda k, m: root / m), \
             patch.object(check, "source", lambda k: train), patch.object(check, "CFG", cfg):
            check.check(kind, method)
            estimate, _ = check.final(kind, method)
        pg = check.verify(train, layers, estimate)["replayed_pg"]
        if not pg <= cfg["gtol"]:
            raise ValueError("Projected gradient tolerance not met")
        reports.append(dict(network=kind, seed=mask.outer_seed, method=method,
                            train=sum(train.counts.values()), test=meta["test_count"], pg=pg))
        fits[method], samples[method] = estimate, layers
    if len(start_hashes) != 1:
        raise ValueError("Unequal starts")
    return fits, samples, reports
