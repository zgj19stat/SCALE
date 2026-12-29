"""D.7 checks on small graphs and the final sufficient statistics."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.cscn_v2.validation import completion, fit, loss_bounds, split
from experiments.real_data import storage
from experiments.real_data.split import Masks, partition
from experiments.real_data.validation import config, domain, toy
from paper import cscn_validation as paper
from scale import likelihood


class ValidationTests(unittest.TestCase):
    def test_grid_and_partial_loss(self):
        gen = np.random.default_rng(48)
        n = 11
        for m in (2, 3, 5, 8):
            all_edges = domain(n, m)
            test = Masks(4102, 4101, .1).test(m, all_edges)
            fits = [likelihood.Estimate(gen.normal(size=(n, 3)), {m: float(-m)}, {})
                    for _ in range(2)]
            eta = [f.beta[m] + likelihood.scores(f.theta, all_edges, likelihood.INNER) for f in fits]
            self.assertLessEqual(np.exp(eta[0]).sum(), loss_bounds.mass_bound(fits[0], m))
            count, expected, loss = loss_bounds.region(
                np.arange(n, dtype=np.int32), m, np.uint64(4101),
                fits[0].theta, -float(m), fits[1].theta, -float(m))
            self.assertEqual(count, test.sum())
            np.testing.assert_allclose(expected, [expit(v[test]).sum() for v in eta])
            self.assertAlmostEqual(loss, np.logaddexp(0., eta[1][test]).sum())
            # Pick one positive outside the subset and check the actual loss ratio.
            group = np.arange(n-1, dtype=np.int32)
            inside = (all_edges < n-1).all(axis=1)
            indices = np.flatnonzero(test & ~inside)
            if len(indices):
                positive = np.zeros(len(all_edges), bool)
                positive[indices[0]] = True
                _, _, neg = loss_bounds.region(group, m, np.uint64(4101),
                                              fits[0].theta, -float(m), fits[1].theta, -float(m))
                exact = [np.logaddexp(0., np.where(positive, -v, v)[test]).sum() for v in eta]
                pos = [np.logaddexp(0., -v[positive]).sum() for v in eta]
                bound = (neg+pos[1]) / (loss_bounds.mass_bound(fits[0], m)+pos[0])
                self.assertLessEqual(bound, exact[1]/exact[0])

    def test_pooled_floor(self):
        rows = [dict(uniform_positive=1, uniform_lower=1, scale_positive=1, scale_upper=1),
                dict(uniform_positive=3, uniform_lower=8, scale_positive=3, scale_upper=2)]
        self.assertEqual(paper.pooled(rows), 1.85)

    def test_ties_and_eligible_denominator(self):
        self.assertAlmostEqual(completion.top_ten(np.r_[np.ones(9), np.zeros(3)], 9), 1/3)
        self.assertEqual(completion.win(np.array([3., 3., 4., 1.]), 1,
                                        np.array([True, False, True, True])), .5)
        self.assertEqual(paper.ratios(dict(queries=10, eligible=2, scale_hits=4,
                                           uniform_hits=6, frequency_hits=7,
                                           scale_wins=1.5, uniform_wins=.5)),
                         [.4, .6, .7, .2, .75, .25])

    def test_canonical_completions(self):
        for key in (3, (1, 2), (2, 2)):
            edges = domain(12, key)
            mask = Masks(4102, 4101, .1)
            held = edges[mask.test(key, edges)]
            for row in held[:4]:
                for i, x in enumerate(row):
                    ctx = np.delete(row, i)
                    valid = np.arange(12, dtype=np.int32) + int(x >= 12)*12
                    valid = valid[~np.isin(valid % 12, ctx % 12)]
                    rows = np.sort(np.column_stack([np.tile(ctx, (len(valid), 1)), valid]), axis=1)
                    options = valid[mask.test(key, rows)]
                    excluded = set(options[options != x][:1])
                    pool, j = completion.candidates(12, key, ctx, x, mask, excluded | {x})
                    self.assertEqual(pool[j], x)
                    np.testing.assert_array_equal(pool, [v for v in options if v not in excluded])

    def test_paper_groups_override_hash_and_train_wins(self):
        graph = toy(True, n=10)
        papers = {tuple(e): {"train"} for rows in graph.observed.values() for e in rows}
        a, b = list(papers)[:2]
        papers[a] = {"held"}
        papers[b].add("held")
        with patch.object(split, "paper_test", lambda p: p == "held"):
            mask, train, held = split.split(graph, split.PAPER, papers)
        self.assertEqual({tuple(x) for rows in held.values() for x in rows}, {a})
        self.assertEqual(split.paper_counts(papers, held, mask),
                         dict(held_pairs=1, duplicate_pairs=1, papers=1))
        for k, rows in train.observed.items():
            self.assertFalse(mask.test(k, rows).any())
            all_edges = domain(graph.n, k)
            absent = np.array([e for e in all_edges if tuple(e) not in papers])
            np.testing.assert_array_equal(mask.test(k, absent), mask.plain.test(k, absent))

    def test_directed_sampler_and_scoring(self):
        graph = toy(True, n=12)
        mask = Masks(4102, 4101, .1)
        train, held = partition(graph, mask)
        cfg = dict(config(), grid=3, preliminary=50, initial_steps=3, refit_steps=2,
                   final_steps=5, min_accept=0., test_fraction=.1)
        fits = {}
        with tempfile.TemporaryDirectory() as root, threadpool_limits(limits=1):
            for method in split.METHODS:
                dest = Path(root) / method
                dest.mkdir()
                fit.train_one(train, mask, method, cfg, dest)
                self.assertTrue((dest/"initial.sha256").exists())
                fits[method], _ = storage.load_fit(dest)
                for k, layer in storage.load_layers(dest).items():
                    self.assertFalse(mask.test(k, layer.edges).any())
                    np.testing.assert_array_equal(layer.edges[layer.y], train.observed[k])
                    self.assertTrue(np.isfinite(layer.offset).all())
        scores = completion.summarize(train, held, mask, fits)
        self.assertEqual(sum(r["queries"] for r in scores.values()), sum(x.size for x in held.values()))

    def test_paper_records_and_tables(self):
        d4, d5, d = paper.summarize(paper.RECORDS)
        self.assertEqual([min(r[i] for r in d4) for i in (3, 4)], [15.57, 72.25])
        self.assertEqual(d["matched_wins"], [5, 4, 5])
        self.assertLess(d["max_positive_difference"], 3.)
        self.assertEqual(d["restart"], 727766)
        self.assertEqual(d["frequent"], [8022, 71])
        self.assertEqual(d["shared_paper"], 97.3)
        self.assertEqual([d["duplicate"], d["pairs"], d["papers"]], [1707, 16637, 2774])
        self.assertEqual(d["paper_weighted"], [59.42, 58.27, 56.17, 55.21])
        self.assertEqual(d5[0], [11.67, 7.62, 6.64, 75.6, 70.48, 64.4])
        for name, text in paper.tables(d4, d5):
            self.assertEqual(text, (paper.HERE/"tables"/f"cscn-{name}.tex").read_text())

    def test_altered_records_fail(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p/"SHA256SUMS").write_bytes((paper.RECORDS/"SHA256SUMS").read_bytes())
            (p/"completion.csv").write_text("wrong data\n")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                paper.read(p, "completion")
