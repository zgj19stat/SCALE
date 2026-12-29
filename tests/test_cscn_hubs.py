"""Hub rankings and community tags are summaries of the full-data networks."""
import unittest
from csv import DictReader

from experiments.cscn_v2.projection import robust_reach
from experiments.cscn_v2.run import R
from experiments.cscn_v2.themes import match, verify


class TestHubs(unittest.TestCase):
    def test_drop_one_paper(self):
        self.assertEqual(robust_reach({}), (0, 0))
        self.assertEqual(robust_reach({'one': {1, 2, 3}}), (3, 0))
        books = {'a': {1, 2, 3}, 'b': {2, 3, 4}, 'c': {5, 6}}
        self.assertEqual(robust_reach(books), (6, 4))
        # Deleting the paper with the most contacts need not give the minimum.
        self.assertEqual(robust_reach({'a': {1, 2, 3}, 'b': {2, 3}, 'c': {4, 5}}), (5, 3))
        self.assertEqual(robust_reach({'a': {1, 2}, 'b': {1, 2}}), (2, 2))

    def test_by_role(self):
        with (R / "authors.csv").open() as f:
            authors = list(DictReader(f))
        with (R / "hubs.csv").open() as f:
            hubs = list(DictReader(f))
        for role in 'ZUV':
            key = role + '_'
            def rank(a):
                return (-int(a[key+'robust_peers']), -int(a[key+'distinct_peers']),
                        -int(a[key+'support']), a['author_id'])
            for a in authors:
                self.assertTrue(0 <= int(a[key+'robust_peers']) <= int(a[key+'distinct_peers']))
            groups = {a[key+'group'] for a in authors if a[key+'shown'] == 'True'}
            for group in groups:
                top = sorted((a for a in authors if a[key+'group'] == group), key=rank)[:2]
                listed = [v for v in hubs if v['role']+v['group'] == group]
                self.assertEqual([a['author_id'] for a in top], [v['author_id'] for v in listed])
                self.assertEqual([a[key+'robust_peers'] for a in top], [v['robust_peers'] for v in listed])
            self.assertEqual(sum(a[key+'hub']=='True' for a in authors), 2*len(groups))
        self.assertEqual(len(hubs), 56)

    def test_title_evidence(self):
        verify(R)
        self.assertEqual(match("A Bayesian model of mortality", "bayesBio"), ['bayesian', 'mortality'])
        self.assertEqual(match("Mortality by cohort", "bayesBio"), [])
        self.assertEqual(match("Bayesian model", "bayesBio"), [])


if __name__ == '__main__':
    unittest.main()
