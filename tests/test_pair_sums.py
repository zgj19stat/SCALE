"""Direct summation over teams of two against enumeration and against the series."""
import unittest
from itertools import combinations

import numpy as np

from experiments.cscn.coauthor_fit import pair_sums, sums


class PairSums(unittest.TestCase):
    def test_direct_sum(self):
        rng = np.random.default_rng(5)
        theta = np.column_stack((rng.normal(0, .5, 90), rng.normal(0, .8, (90, 2))))
        b, total = pair_sums(theta, 40, block=17)
        i, j = np.array(list(combinations(range(90), 2))).T
        s = b + theta[i, 0] + theta[j, 0] + (theta[i, 1:] * theta[j, 1:]).sum(1) / np.sqrt(2)
        self.assertAlmostEqual((1 / (1 + np.exp(-s))).sum(), 40, places=7)
        self.assertAlmostEqual(np.logaddexp(0, s).sum(), total, places=7)
        series = sums(theta, 2, 40)
        self.assertLess(abs(series[0] - b), 2e-3)
        self.assertLess(abs(series[1] / total - 1), 2e-3)


if __name__ == "__main__":
    unittest.main()
