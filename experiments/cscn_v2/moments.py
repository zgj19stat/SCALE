"""Post-fit moments of the tensor score over disjoint teams. No draws or refits."""

import numpy as np




from experiments.real_data.validation import domain
from scale.directed import directed_suffix
from scale.tensor import risk_size, tensor_scores




def means(w, n, cap=5):
    # The coefficient of x^a y^b in prod_i(1+x U_i + y V_i) sums
    # products over all disjoint teams of those sizes. Expand f^2 by rank pair.
    def coefficients(z):
        return directed_suffix(z[:n].copy(), z[n:].copy(), cap, cap)[0].copy()

    r = w.shape[1]
    first = sum(coefficients(w[:, i]) for i in range(r))
    second = sum(
        (1 if i == j else 2) * coefficients(w[:, i] * w[:, j]) for i in range(r) for j in range(i + 1)
    )
    res = {}
    for a in range(1, cap + 1):
        for b in range(1, cap + 1):
            if a + b > n:
                continue
            n_ab = risk_size(n, (a, b))
            avg = first[a, b] / (n_ab * np.sqrt(a + b))
            mean_sq = second[a, b] / (n_ab * (a + b))
            assert mean_sq >= -1e-16
            res[a, b] = (avg, np.sqrt(max(0, mean_sq)))
    return res


def check():
    w = np.random.default_rng(12).normal(size=(20, 2))
    for (a, b), values in means(w, 10).items():
        e = domain(10, (a, b))
        f = tensor_scores(w, e)
        np.testing.assert_allclose(values, [f.mean(), np.sqrt((f * f).mean())], rtol=1e-11, atol=1e-13)
