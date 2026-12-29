"""Degree-adjusted likelihoods for the simulation and the one-step estimator."""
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


@njit(cache=True)
def vertex_information(theta, beta, edges, y, offset, target, u, j_info):
    m = edges.shape[1]
    rank = theta.shape[1] - 1
    c_m = 1 / sqrt(rank * m * (m - 1) / 2)
    totals = np.empty(rank)
    squares = np.empty(rank)
    gradients = np.empty((m, rank + 1))
    for row, edge in enumerate(edges):
        eta = beta + offset[row] + edge_score(theta, edge, c_m, target, totals, squares, gradients, True)
        p = logistic(eta)
        v = p * logistic(-eta)
        for k, i in enumerate(edge):
            for a in range(rank + 1):
                u[i, a] += (y[row] - p) * gradients[k, a]
                for b in range(rank + 1):
                    j_info[i, a, b] += v * gradients[k, a] * gradients[k, b]


@dataclass
class Estimate:
    theta: np.ndarray
    beta: dict
    optimizer: dict
    target: int = INNER
    stability: dict | None = None
    information_issues: dict | None = None

    def predict(self, m, edges):
        score = scores(self.theta, edges, self.target)
        if self.target == HYPERBOLIC:
            return expit(self.beta[m]) * expit(score)
        return expit(self.beta[m] + score)


def projected_gradient_inf(x, gradient, bounds):
    """Infinity norm of x - projection(x - gradient) in optimizer coordinates."""
    lower, upper = np.asarray(bounds).T
    return float(np.max(np.abs(np.clip(gradient, x - upper, x - lower))))


def optimize(initial, layers, counts, expected, *, previous=None, steps=520, target=INNER,
             fit_alpha=True, directed=False, checkpoint=None, balance_intercepts=False, ridge=0.):
    size, width = initial.shape
    n = size // 2 if directed else size
    basis = CenteringBasis(n)

    def risk_size(key):
        if directed:
            m_t, m_h = key
            return comb(n, m_t) * comb(n - m_t, m_h)
        return comb(n, key)

    def to_centered(coordinates):
        return np.concatenate([block - block.mean(axis=0) for block in coordinates.reshape(-1, n, coordinates.shape[1])])

    def adjoint(x):
        return np.concatenate([basis.adjoint(block) for block in x.reshape(-1, n, x.shape[-1])])
    orders = tuple(layers)
    rates = {m: (counts[m] + .5) / (risk_size(m) + 1) for m in orders}
    beta0 = {m: log(p / (1 - p)) for m, p in rates.items()}
    if target == HYPERBOLIC:
        beta0 = {m: log(min(.8, 4*p) / (1 - min(.8, 4*p))) for m, p in rates.items()}
    if previous is not None:
        beta0.update(previous)
    columns = slice(0 if fit_alpha else 1, None)
    free_width = width if fit_alpha else width - 1
    dim = (size - size // n) * free_width
    theta0 = adjoint(to_centered(initial[:, columns]))
    start = np.r_[theta0.ravel(), [beta0[m] for m in orders]]
    normalizer = sum(expected[m] for m in orders)

    def unpack(x):
        packed = x[:dim].reshape(-1, n - 1, free_width)
        centered = np.concatenate([basis.forward(block) for block in packed])
        return centered if fit_alpha else np.column_stack((np.zeros(size), centered))

    if balance_intercepts:
        if checkpoint is not None:
            raise ValueError("OT-only preconditioner does not support trajectory checkpoints")
        from scale.balanced import solve, units
        from scale.hyper_kernel import hyper_loss
        scales = units(n, orders, expected)

    def objective(x):
        theta = unpack(x)
        g = np.zeros_like(theta)
        beta_grad = np.zeros(len(orders))
        loss = 0.
        for j, m in enumerate(orders):
            for edges, y, offset, weight in layers[m]():
                if balance_intercepts and target == HYPERBOLIC:
                    value, slope = hyper_loss(theta, x[dim + j], edges, y, offset, weight, g)
                else:
                    value, slope = layer_loss(theta, x[dim + j], edges, y, offset, weight, target, g)
                loss += value
                beta_grad[j] += slope
        if ridge > 0.:
            # Penalty (ridge / 2) * sum_i ||z_i||^2 on the latent positions, not the degree parameters.
            z = theta[:, 1:]
            loss += .5 * ridge * float(np.square(z).sum())
            g[:, 1:] += ridge * z
        return loss / normalizer, np.r_[adjoint(g[:, columns]).ravel(), beta_grad] / normalizer

    bounds = [(-6., 6.)] * dim + [(min(-60., log(rates[m]) - 8.), 6.) for m in orders]
    options = dict(ftol=1e-10, gtol=3e-6, maxiter=steps)

    def snapshot(x, fun, jac, nit, nfev, success, message, *, interim=False):
        info = dict(converged=bool(success), message=str(message), iterations=int(nit),
                    evaluations=int(nfev), objective=float(fun))
        if checkpoint is not None:
            info["projected_gradient_inf"] = projected_gradient_inf(x, jac, bounds)
            info["checkpoint_source"] = "accepted_iterate" if interim else "solver_return"
        return Estimate(unpack(x), dict(zip(orders, x[dim:])), info, target)

    if balance_intercepts:
        result = solve(objective, start, bounds, options, scales)
        x = result.x
        point = snapshot(x,result.fun,result.jac,result.nit,result.nfev,result.success,result.message)
        lo,hi=np.asarray(bounds).T
        at_bound=(x<=lo)|(x>=hi)
        point.optimizer.update(projected_gradient_inf=float(result.physical_pg),
                               basis_coefficients_at_bound=int(at_bound[:dim].sum()),
                               intercepts_at_bound=int(at_bound[dim:].sum()),
                               max_radius=float(np.linalg.norm(point.theta[:,1:],axis=1).max()),
                               max_abs_alpha=float(np.max(np.abs(point.theta[:,0]))),
                               scaling={str(m): float(v) for m,v in zip(orders,scales)})
        return point
    if checkpoint is None:
        fit = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds, options=options)
        return snapshot(fit.x, fit.fun, fit.jac, fit.nit, fit.nfev, fit.success, fit.message)

    # A single optimizer call preserves the line search and all curvature pairs.
    # Count accepted iterations, never trial points. Retain only the last gradient.
    caps = (steps, 2 * steps, 4 * steps)
    iterations = evaluations = 0
    latest_x = latest_gradient = None
    snapshots = {}

    def tracked(x):
        nonlocal evaluations, latest_x, latest_gradient
        value, latest_gradient = objective(x)
        latest_x = x
        evaluations += 1
        return value, latest_gradient

    def accepted(intermediate_result):
        nonlocal iterations
        iterations += 1
        if iterations in caps[:-1]:
            if not np.array_equal(intermediate_result.x, latest_x):
                raise RuntimeError("L-BFGS-B accepted an iterate without its matching gradient")
            point = snapshot(intermediate_result.x, intermediate_result.fun, latest_gradient,
                             iterations, evaluations, False, "CHECKPOINT: ITERATIONS REACHED LIMIT",
                             interim=True)
            snapshots[iterations] = point
            checkpoint(iterations, point)

    fit = minimize(tracked, start, jac=True, method="L-BFGS-B", bounds=bounds,
                   callback=accepted, options=dict(options, maxiter=caps[-1]))
    if iterations != fit.nit or evaluations != fit.nfev:
        raise RuntimeError("L-BFGS-B callback and optimizer counts differ")
    terminal = snapshot(fit.x, fit.fun, fit.jac, fit.nit, fit.nfev, fit.success, fit.message)
    for cap in caps:
        if cap not in snapshots:
            # Early termination is recorded at its actual iteration, including failures.
            snapshots[cap] = terminal
            checkpoint(cap, terminal)
    return snapshots[steps]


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


def one_step(estimate, layers):
    if estimate.target != INNER:
        raise ValueError("The registered one-step comparisons use the inner-product model")
    u = np.zeros_like(estimate.theta)
    j_info = np.zeros((*u.shape, u.shape[1]))
    for m, batches in layers.items():
        for edges, y, offset, weight in batches():
            if weight is not None:
                raise ValueError("The one-step information requires the corrected likelihood")
            vertex_information(estimate.theta, estimate.beta[m], edges, y, offset, estimate.target,
                               u, j_info)
    # A singular block cannot supply an interval. Keep its pilot value only
    # as a nuisance coordinate, without replacing an inverse by a pseudoinverse.
    covariance = np.full(j_info.shape, np.nan)
    finite = np.isfinite(j_info).all(axis=(1, 2)) & np.isfinite(u).all(axis=1)
    j_info = (j_info + j_info.transpose(0, 2, 1)) * .5
    spectrum = np.linalg.eigvalsh(j_info[finite])
    identifiable = finite.copy()
    identifiable[finite] = spectrum[:, 0] > np.maximum(
        1e-10, np.finfo(float).eps * u.shape[1] * spectrum[:, -1])
    issues = {"nonfinite_score_or_information": np.flatnonzero(~finite).tolist(),
              "singular_information": np.flatnonzero(finite & ~identifiable).tolist()}
    try:
        covariance[identifiable] = np.linalg.inv(j_info[identifiable])
    except np.linalg.LinAlgError:
        for i in np.flatnonzero(identifiable):
            try:
                covariance[i] = np.linalg.inv(j_info[i])
            except np.linalg.LinAlgError:
                pass
    updated = estimate.theta.copy()
    updated[identifiable] += np.einsum("nij,nj->ni", covariance[identifiable], u[identifiable])
    invalid = identifiable & (~np.isfinite(covariance).all(axis=(1, 2)) | ~np.isfinite(updated).all(axis=1))
    issues["invalid_inverse_or_update"] = np.flatnonzero(invalid).tolist()
    covariance[invalid] = np.nan
    updated[invalid] = estimate.theta[invalid]
    return Estimate(updated, estimate.beta, estimate.optimizer, estimate.target,
                    information_issues=issues), covariance
