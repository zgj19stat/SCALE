"""Scores and losses of the occurrence models, their maximization over given sets of hyperedges, and spectral starting values."""
from dataclasses import dataclass
from math import comb, log, sqrt

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from scale.sampling import CenteringBasis
from scale.hyperbolic import hyperbolic_score

INNER, DISTANCE, TRIADIC, HYPERBOLIC = range(4)


@njit(cache=True, inline="always")
def edge_score(theta, edge, c_m, target, totals, squares, gradients, derivative):
    if target == HYPERBOLIC:
        return hyperbolic_score(theta, edge, gradients, derivative)
    m = len(edge)
    rank = theta.shape[1] - 1
    score = 0.
    for j in range(rank):
        totals[j] = 0.
        squares[j] = 0.
    for i in edge:
        score += theta[i, 0]
        for j in range(rank):
            x = theta[i, j + 1]
            totals[j] += x
            squares[j] += x * x
    for j in range(rank):
        total, square = totals[j], squares[j]
        if target == DISTANCE:
            score += .5 * c_m * (total * total - m * square)
        else:
            score += .5 * c_m * (total * total - square)
        if derivative:
            for k in range(m):
                x = theta[edge[k], j + 1]
                multiplier = m if target == DISTANCE else 1
                gradients[k, j + 1] = c_m * (total - multiplier * x)
    if derivative:
        for k in range(m):
            gradients[k, 0] = 1.
    if target == TRIADIC and m >= 3:
        c_tri = .5 / sqrt(rank * m * (m - 1) * (m - 2) / 6)
        for j in range(rank):
            total, square = totals[j], squares[j]
            cube = 0.
            for k in range(m):
                x = theta[edge[k], j + 1]
                cube += x * x * x
                if derivative:
                    gradients[k, j + 1] += c_tri * ((total - x)**2 - (square - x*x)) / 2
            score += c_tri * (total**3 - 3 * total * square + 2 * cube) / 6
    return score


@njit(cache=True)
def scores(theta, edges, target):
    m = edges.shape[1]
    rank = theta.shape[1] - 1
    c_m = 1 / sqrt(rank * m * (m - 1) / 2)
    totals = np.empty(rank)
    squares = np.empty(rank)
    gradients = np.empty((m, rank + 1))
    result = np.empty(len(edges))
    for j, edge in enumerate(edges):
        result[j] = edge_score(theta, edge, c_m, target, totals, squares, gradients, False)
    return result


@njit(cache=True, inline="always")
def logistic(x):
    if x >= 0:
        return 1. / (1. + np.exp(-x))
    y = np.exp(x)
    return y / (1. + y)


@njit(cache=True)
def layer_loss(theta, beta, edges, y, offset, weight, target, grad):
    m = edges.shape[1]
    rank = theta.shape[1] - 1
    c_m = 1 / sqrt(rank * m * (m - 1) / 2)
    totals = np.empty(rank)
    squares = np.empty(rank)
    gradients = np.empty((m, rank + 1))
    loss = 0.
    beta_grad = 0.
    for row, edge in enumerate(edges):
        score = edge_score(theta, edge, c_m, target, totals, squares, gradients, True)
        if target == HYPERBOLIC:
            p = logistic(beta) * logistic(score)
            log_p = -np.logaddexp(0., -beta) - np.logaddexp(0., -score)
            eta = log_p - np.log1p(-p) + offset[row]
            score_multiplier = logistic(-score) / (1. - p)
            beta_multiplier = logistic(-beta) / (1. - p)
        else:
            eta = beta + score + offset[row]
            score_multiplier = beta_multiplier = 1.
        signed = -eta if y[row] else eta
        w = 1. if weight is None else weight[row]
        loss += w * (max(signed, 0.) + np.log1p(np.exp(-abs(signed))))
        residual = w * (-logistic(-eta) if y[row] else logistic(eta))
        beta_grad += beta_multiplier * residual
        residual *= score_multiplier
        for k, i in enumerate(edge):
            for j in range(rank + 1):
                grad[i, j] += residual * gradients[k, j]
    return loss, beta_grad


@dataclass
class Estimate:
    theta: np.ndarray
    beta: dict
    optimizer: dict
    target: int = INNER

    def predict(self, m, edges):
        score = scores(self.theta, edges, self.target)
        if self.target == HYPERBOLIC:
            return expit(self.beta[m]) * expit(score)
        return expit(self.beta[m] + score)


def optimize(initial, layers, counts, expected, *, previous=None, steps=520, target=INNER, directed=False,
             balance_vertices=False, balance_intercepts=False, ridge=0., loss=layer_loss):
    """Maximize a likelihood over the hyperedges in `layers`, which maps each order to a function returning batches
    (hyperedges, present, offset, weight). The degree parameters and positions are centered, with every coordinate in [-6, 6].

    counts, expected    numbers of present hyperedges, observed (starting intercepts) and expected (scale of the objective)
    previous            starting intercepts of some orders
    balance_vertices    measure every vertex in units of the square root of its degree (scale/vertex_units.py)
    balance_intercepts  measure every intercept in units of the square root of its count (scale/balanced.py)
    ridge               penalty (ridge / 2) sum_i ||z_i||^2 on the positions
    loss                kernel with the signature of `layer_loss`, for example one of scale/kernels.py
    """
    size, width = initial.shape
    n = size // 2 if directed else size
    basis = CenteringBasis(n)

    def risk_size(key):
        if directed:
            m_t, m_h = key
            return comb(n, m_t) * comb(n - m_t, m_h)
        return comb(n, key)

    def to_centered(coordinates):
        return np.concatenate([block - block.mean(axis=0) for block in coordinates.reshape(-1, n, width)])

    def adjoint(x):
        return np.concatenate([basis.adjoint(block) for block in x.reshape(-1, n, width)])

    if target == HYPERBOLIC:
        from scale.hyper_kernel import hyper_loss

        def loss(theta, beta, edges, y, offset, weight, target, grad):
            return hyper_loss(theta, beta, edges, y, offset, weight, grad)

    orders = tuple(layers)
    rates = {m: (counts[m] + .5) / (risk_size(m) + 1) for m in orders}
    beta0 = {m: log(p / (1 - p)) for m, p in rates.items()}
    if target == HYPERBOLIC:
        beta0 = {m: log(min(.8, 4*p) / (1 - min(.8, 4*p))) for m, p in rates.items()}
    if previous is not None:
        beta0.update(previous)
    lower = {m: min(-60., log(rates[m]) - 8.) for m in orders}
    if balance_vertices:
        from scale.vertex_units import solve_by_degree
        theta, beta, info = solve_by_degree(loss, to_centered(initial), beta0, layers, lower, n, target=target,
                                            ridge=ridge, steps=steps)
        return Estimate(theta, beta, info, target)

    # The centered space has n - 1 free coordinates per block and column.
    dim = (size - size // n) * width
    start = np.r_[adjoint(to_centered(initial)).ravel(), [beta0[m] for m in orders]]
    normalizer = sum(expected[m] for m in orders)

    def unpack(x):
        return np.concatenate([basis.forward(block) for block in x[:dim].reshape(-1, n - 1, width)])

    def objective(x):
        theta = unpack(x)
        g = np.zeros_like(theta)
        beta_grad = np.zeros(len(orders))
        total = 0.
        for j, m in enumerate(orders):
            for edges, y, offset, weight in layers[m]():
                value, slope = loss(theta, x[dim + j], edges, y, offset, weight, target, g)
                total += value
                beta_grad[j] += slope
        if ridge > 0.:
            z = theta[:, 1:]
            total += .5 * ridge * float(np.square(z).sum())
            g[:, 1:] += ridge * z
        return total / normalizer, np.r_[adjoint(g).ravel(), beta_grad] / normalizer

    bounds = [(-6., 6.)] * dim + [(lower[m], 6.) for m in orders]
    options = dict(ftol=1e-10, gtol=3e-6, maxiter=steps)
    if balance_intercepts:
        from scale.balanced import solve, units
        scales = units(n, orders, expected)
        fit = solve(objective, start, bounds, options, scales)
    else:
        fit = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds, options=options)
    x = fit.x
    point = Estimate(unpack(x), dict(zip(orders, x[dim:])),
                     dict(converged=bool(fit.success), message=str(fit.message), iterations=int(fit.nit),
                          evaluations=int(fit.nfev), objective=float(fit.fun)), target)
    if balance_intercepts:
        lo, hi = np.asarray(bounds).T
        at_bound = (x <= lo) | (x >= hi)
        point.optimizer.update(projected_gradient_inf=float(fit.physical_pg),
                               basis_coefficients_at_bound=int(at_bound[:dim].sum()),
                               intercepts_at_bound=int(at_bound[dim:].sum()),
                               max_radius=float(np.linalg.norm(point.theta[:, 1:], axis=1).max()),
                               max_abs_alpha=float(np.max(np.abs(point.theta[:, 0]))),
                               scaling={str(m): float(v) for m, v in zip(orders, scales)})
    return point


def spectral(n, positive, rank, rng):
    left, right = positive.T
    a = coo_matrix((np.ones(len(positive)), (left, right)), shape=(n, n)).tocsr()
    a = a + a.T
    rate = len(positive) / comb(n, 2)
    alpha = np.log(np.asarray(a.sum(1)).ravel() + .5)
    alpha -= alpha.mean()

    def matvec(v):
        return a @ v + rate * (v - v.sum())

    op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    value, vector = eigsh(op, k=rank, which="LA", v0=rng.normal(size=n), tol=1e-10)
    z = vector * np.sqrt(np.maximum(value, .1))
    z = .55 * (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-12)
    return np.column_stack((alpha, z))
