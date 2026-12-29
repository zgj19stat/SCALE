"""Regression tests on generated arrays only, independent of CSCN fitting."""

import unittest

import numpy as np

from experiments.real_data.design import sample_crossfit as original
from experiments.real_data.split import Masks
from experiments.real_data.validation import config, toy
from scale.likelihood import Estimate
from scale.tensor import TensorEstimate

from experiments.cscn_v2.moments import check
from experiments.cscn_v2.observed import sample_crossfit


class DiagnosticsTests(unittest.TestCase):
    def test_rejects_other_snapshot_with_same_version(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from experiments.cscn_v2 import run

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch.object(run, "RELEASE", path):
                info = dict(version="V2", status="frozen", authors=26672)
                (path / "version.json").write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "2026-12-29"):
                    run.release()
                info.update(frozen_on="2026-12-29", authors=30045, paper_authors=125305)
                (path / "version.json").write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "manifest"):
                    run.release()

    def test_moments_match_enumeration(self):
        check()

    def test_recording_preserves_draws(self):
        g = toy(True)
        rng = np.random.default_rng(199)
        working = Estimate(rng.normal(0, 0.6, (2 * g.n, 3)), {}, {})
        target = TensorEstimate(g.n, rng.normal(size=(2 * g.n, 2)), np.zeros(4), {}, {})
        cfg = dict(config(), min_accept=0.0, grid=4, preliminary=500, gamma=4)
        for key in g.keys:
            method = "uniform" if sum(key) == 2 else "scale"
            args = g, key, Masks(31, 32), method, working, target, cfg, 19
            base, ref = original(*args)
            new, info = sample_crossfit(*args)
            for prop in ("edges", "y", "offset"):
                np.testing.assert_array_equal(getattr(base, prop), getattr(new, prop))
            self.assertEqual({k: info[k] for k in ref}, ref)
            self.assertLessEqual(info["thinned_draws"], info["pure_draws"])
            self.assertLessEqual(info["pure_draws"], info["raw_draws"])
            if method == "uniform":
                self.assertEqual(info["pure_draws"], info["raw_draws"])
            else:
                self.assertLess(info["pure_draws"], info["raw_draws"])
