"""Sums of the odds for two interactions without nonnegative joining odds, against enumeration (Supplement A.3)."""
from itertools import combinations
from math import comb, factorial
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
N, ORDERS, STEP, DEGREE = 26, (3, 4, 5), .6, 8


def coefficient(a, m):
    """Coefficient of x^m in the product of 1 + a_i x for every column of a, by the recursion over the vertices."""
    e = np.zeros((m + 1, a.shape[1]), a.dtype)
    e[0] = 1
    for x in a:
        for j in range(m, 0, -1):
            e[j] += x * e[j - 1]
    return e[m]


def indefinite(alpha, z, m):
    """Relative error for c_m times the sum of z_i' diag(1, -1) z_j over pairs, and the largest absolute interaction."""
    E, c, sign = np.array(list(combinations(range(N), m))), (2 * comb(m, 2))**-.5, np.array([1., -1.])
    interaction = c / 2 * ((z[E].sum(1)**2 - (z[E]**2).sum(1)) @ sign)
    grid = np.arange(-9, 10) * STEP
    x, y = (g.ravel() for g in np.meshgrid(grid, grid))
    weight = STEP**2 / (2 * np.pi) * np.exp(-(x**2 + y**2) / 2)
    factors = np.exp(alpha - c / 2 * (z**2 @ sign))[:, None] * np.exp(c**.5 * (np.outer(z[:, 0], x) + 1j * np.outer(z[:, 1], y)))
    exact = np.exp(alpha[E].sum(1) + interaction).sum()
    return abs((weight * coefficient(factors, m)).sum() - exact) / exact, np.abs(interaction).max()


def tensor(alpha, z, m):
    """Relative error for the sum over coordinates of the products over members, and the range of the interaction."""
    E = np.array(list(combinations(range(N), m)))
    interaction = z[E].prod(1).sum(1)
    powers = [(p, q) for p in range(DEGREE + 1) for q in range(DEGREE + 1 - p)]
    factors = np.column_stack([np.exp(alpha) * z[:, 0]**p * z[:, 1]**q for p, q in powers])
    total = coefficient(factors, m) @ [1 / (factorial(p) * factorial(q)) for p, q in powers]
    exact = np.exp(alpha[E].sum(1) + interaction).sum()
    return abs(total - exact) / exact, interaction.min(), interaction.max(), len(powers)


def errors():
    rng = np.random.default_rng(4)
    alpha, z = rng.normal(0, .5, N), rng.normal(0, 1, (N, 2))
    a = [indefinite(alpha, z, m) for m in ORDERS]
    b = [tensor(alpha, .9 * np.clip(z, -1.3, 1.3), m) for m in ORDERS]
    return dict(indefinite_error=max(x[0] for x in a), indefinite_interaction=max(x[1] for x in a),
                tensor_error=max(x[0] for x in b), tensor_low=min(x[1] for x in b), tensor_high=max(x[2] for x in b),
                tensor_terms=b[0][3])


class Expansions(unittest.TestCase):
    def test_errors(self):
        found = errors()
        self.assertLess(found["indefinite_error"], 5e-4)
        self.assertLess(found["tensor_error"], 2e-6)


if __name__ == "__main__":
    unittest.main()
