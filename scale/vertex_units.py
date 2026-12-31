"""L-BFGS-B with each vertex measured in units of the square root of its degree.

The information of a vertex is proportional to its number of present hyperedges, and that of an intercept to the number of
present hyperedges of its order. The likelihood, its maximizer and the draws do not change, only the coordinates of the search.
"""

import numpy as np
from scipy.optimize import minimize


def solve_by_degree(
    loss, theta0, beta0, layers, lower, n, *, target, ridge=0.0, steps=520, bound=6.0, ftol=1e-10, gtol=3e-6
):
    size, width = theta0.shape
    orders = tuple(layers)
    dim = size * width
    degree = np.zeros(size)
    count = []
    for m in orders:
        k = 0
        for E, y, _, _ in layers[m]():
            degree += np.bincount(E[y].ravel(), minlength=size)
            k += int(y.sum())
        count.append(k)
    unit = np.repeat(np.sqrt((degree + 1.0) / (degree.mean() + 1.0)), width)
    unit_b = np.sqrt(np.maximum(1.0, np.array(count) / (degree.mean() + 1.0)))
    norm = float(sum(count))

    def center(t):
        for a in range(0, size, n):
            t[a : a + n] -= t[a : a + n].mean(0)
        return t

    def objective(x):
        theta = center((x[:dim] / unit).reshape(size, width))
        g = np.zeros_like(theta)
        gb = np.zeros(len(orders))
        value = 0.0
        for j, m in enumerate(orders):
            for E, y, o, w in layers[m]():
                v, s = loss(theta, x[dim + j] / unit_b[j], E, y, o, w, target, g)
                value += v
                gb[j] += s
        if ridge > 0.0:
            value += 0.5 * ridge * float(np.square(theta[:, 1:]).sum())
            g[:, 1:] += ridge * theta[:, 1:]
        return value / norm, np.r_[center(g).ravel() / unit, gb / unit_b] / norm

    x = np.r_[np.clip(theta0, -bound, bound).ravel() * unit, np.array([beta0[m] for m in orders]) * unit_b]
    limits = [(-bound * u, bound * u) for u in unit] + [(lower[m] * u, 6.0 * u) for m, u in zip(orders, unit_b)]
    res = minimize(
        objective, x, jac=True, method="L-BFGS-B", bounds=limits, options=dict(ftol=ftol, gtol=gtol, maxiter=steps)
    )
    theta = center((res.x[:dim] / unit).reshape(size, width))
    return (
        theta,
        {m: float(res.x[dim + j] / unit_b[j]) for j, m in enumerate(orders)},
        dict(
            converged=bool(res.success),
            message=str(res.message),
            iterations=int(res.nit),
            evaluations=int(res.nfev),
            objective=float(res.fun),
        ),
    )
