"""Difference sampling for occurrence models without a product form.

Let f_e(theta) be the odds of the fitted model and W_e(phi) = exp{gamma_m + s_e(phi)} those of a working inner-product model
fitted by SCALE. scale/lattice.py gives the sum C_m(phi) = sum_e W_e(phi) over all possible hyperedges for any phi. With a
smooth map phi = T(theta) and draws e_1, ..., e_B of known probabilities q, the gradient of sum_e log{1 + f_e(theta)} is
estimated without bias by that of
    C_m{T(theta)} + (1/B) sum_j [log{1 + f(theta)} - W{T(theta)}]_{e_j} / q(e_j).
Each round fixes the draws, expands W{T(theta)} to second order around the working model and maximizes the resulting
likelihood. The draws may depend on all responses, because the sum runs over every possible hyperedge, present or absent.
"""

from math import sqrt
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit

from scale import direct
from scale.design import ProductProposal
from scale.generate import rng_for
from scale.heavy import edge_scores
from scale.hyper_kernel import hyper_loss
from scale.lattice import Layer
from scale.likelihood import (
    HYPERBOLIC,
    INNER,
    TRIADIC,
    Estimate,
    edge_score,
    layer_loss,
    logistic,
    optimize,
    scores,
    spectral,
)


def target_loss(theta, beta, E, y, o, w, target, g):
    return (
        hyper_loss(theta, beta, E, y, o, w, g)
        if target == HYPERBOLIC
        else layer_loss(theta, beta, E, y, o, w, target, g)
    )


@njit(cache=True)
def match(theta, phi, beta, gamma, E, w, target, A, B):
    """Normal equations of the regression of the gradients of the fitted model on those of the working model and on z, over
    draws and members. Returns the estimated variance of the difference and of the odds alone, relative to the mean.
    """
    m = E.shape[1]
    r = theta.shape[1] - 1
    c = 1 / sqrt(r * m * (m - 1) / 2)
    a = np.empty(r)
    b = np.empty(r)
    G = np.empty((m, r + 1))
    H = np.empty((m, r + 1))
    x = np.empty(r + 1)
    first = second = plain = 0.0
    for j in range(len(E)):
        s = edge_score(theta, E[j], c, target, a, b, G, True)
        t = edge_score(phi, E[j], c, INNER, a, b, H, True)
        if target == HYPERBOLIC:
            p = logistic(beta) * logistic(s)
            mult = p * logistic(-s) / (1 - p)
        else:
            p = logistic(beta + s)
            mult = p
        W = np.exp(gamma + t)
        v = w[j] * w[j]
        first += v * (p - W) ** 2
        second += v * p * p
        plain += w[j] * p
        for k in range(m):
            i = E[j, k]
            for l in range(r):
                x[l] = W * H[k, l + 1]
            for q in range(r):
                x[r] = 2 * W * theta[i, q + 1]
                y = mult * G[k, q + 1]
                for l in range(r + 1):
                    B[q, l] += v * x[l] * y
                    for h in range(r + 1):
                        A[q, l, h] += v * x[l] * x[h]
    return first / plain, second / plain


@njit(cache=True)
def slopes(theta, beta, E, w, target, out):
    """Mean square of every coordinate of the gradient of the log odds per member, over hyperedges weighted by their odds."""
    m = E.shape[1]
    r = theta.shape[1] - 1
    c = 1 / sqrt(r * m * (m - 1) / 2)
    a = np.empty(r)
    b = np.empty(r)
    G = np.empty((m, r + 1))
    total = 0.0
    for j in range(len(E)):
        s = edge_score(theta, E[j], c, target, a, b, G, True)
        p = logistic(beta) * logistic(s) if target == HYPERBOLIC else logistic(beta + s)
        mult = logistic(-s) / (1 - p) if target == HYPERBOLIC else 1.0
        total += m * w[j] * p
        for k in range(m):
            for l in range(r + 1):
                out[l] += w[j] * p * (mult * G[k, l]) ** 2
    return total


@njit(cache=True)
def expansion(phi, v, t0, E, W, g):
    """sum_j W_j {1 + x_j + (first-order part)^2 / 2} without the constant, where x_j is the change of the
    working log odds. Subtracts its gradient."""
    m = E.shape[1]
    r = phi.shape[1] - 1
    c = 1 / sqrt(r * m * (m - 1) / 2)
    S = np.empty(r)
    D = np.empty(r)
    value = slope = 0.0
    for j in range(len(E)):
        first = t0
        second = 0.0
        for l in range(r):
            S[l] = D[l] = 0.0
            cross = square = 0.0
            for i in E[j]:
                z, d = phi[i, l + 1], v[i, l + 1]
                S[l] += z
                D[l] += d
                cross += z * d
                square += d * d
            first += c * (S[l] * D[l] - cross)
            second += 0.5 * c * (D[l] * D[l] - square)
        for i in E[j]:
            first += v[i, 0]
        value += W[j] * (first + second + 0.5 * first * first)
        slope += W[j] * (1 + first)
        for i in E[j]:
            g[i, 0] -= W[j] * (1 + first)
            for l in range(r):
                g[i, l + 1] -= W[j] * c * ((1 + first) * (S[l] - phi[i, l + 1]) + D[l] - v[i, l + 1])
    return value, slope


class Draws:
    """Distinct draws from the proposal of the working model, their weights and probabilities."""

    def __init__(self, phi, m, count, seed, stage=24):
        proposal = ProductProposal(phi[:, 0], phi[:, 1:], m, rng_for(seed, 21, m), h=m)
        E = proposal.draw(rng_for(seed, stage, m), int(count))
        E, first, times = np.unique(E, axis=0, return_index=True, return_counts=True)
        self.q = proposal.probabilities(E)
        self.E, self.w, self.count = E.astype(np.int32), times / (count * self.q), int(count)
        self.E64 = E.astype(np.int64)


def fit_difference(
    graph, seed, gamma, *, ridge=1.0, start=40, outer=2, inner=100, stop=3e-3, reach=2.0, offsets=0, h=1.5, tol=1e-6
):
    """Fit the triadic or hyperbolic model with gamma draws per present hyperedge, a number or a dictionary by order.

    ridge          penalty (ridge / 2) sum_i ||z_i||^2
    start          iterations of the likelihood with offsets that gives the starting value
    outer, inner   rounds and iterations per round; a round that moves the parameters by less than `stop` is the last one
    reach          largest move of a coordinate in one round, in standard errors
    offsets        if positive, return the maximizer of the likelihood with offsets on the same draws after this many iterations
    Returns the estimate and the details of the fit."""
    clock = perf_counter()
    obs = graph.observed
    orders = sorted(obs)
    budget = {m: (gamma[m] if isinstance(gamma, dict) else gamma) * len(obs[m]) for m in orders}
    n, w = graph.truth.shape
    r = w - 1
    target = graph.target
    total = sum(len(e) for e in obs.values())
    dim = n * w
    # One working model per group of orders. Pairs have the product form under the triadic model, so they get their own.
    groups = [(2,), tuple(orders[1:])] if target == TRIADIC else [tuple(orders)]
    group = {m: g for g, ms in enumerate(groups) for m in ms}
    working = []
    gamma0 = {}
    restarts = 0
    for ms in groups:
        p, c, i = direct.fit(
            {m: obs[m] for m in ms},
            n,
            working[0] if working else spectral(n, obs[2], r, rng_for(seed, 20)),
            ridge_z=ridge,
        )
        working.append(p)
        gamma0.update(c)
        restarts += i['restarts']
    phi0 = {m: working[group[m]] for m in orders}
    times = dict(working=perf_counter() - clock, restarts=restarts)
    draws = {m: Draws(phi0[m], m, budget[m], seed) for m in orders}
    times['draws'] = perf_counter() - clock

    # Starting value: the target likelihood with offsets on the same draws, for a few iterations.
    layers = {}
    for m in orders:
        D = draws[m]
        present = np.isin(keys(D.E64, n), keys(np.sort(obs[m], axis=1).astype(np.int64), n))
        A = D.E[~present]
        q = D.q[~present]
        P = np.sort(obs[m], axis=1)
        qp = proposal_probabilities(phi0[m], P, m, seed)
        E = np.r_[P, A].astype(np.int32)
        pi = -np.expm1(-D.count * np.r_[qp, q])
        layers[m] = (lambda x: lambda: (x,))((E, np.arange(len(E)) < len(P), -np.log(pi), None))
    begin = orientation(working[0], layers, target, seed) if target == TRIADIC and r == 2 else working[0]
    e = optimize(
        begin,
        layers,
        {m: len(obs[m]) for m in orders},
        graph.expected,
        steps=offsets or start,
        target=target,
        ridge=ridge,
        balance_vertices=True,
    )
    theta, beta = e.theta, dict(e.beta)
    times['start'] = perf_counter() - clock
    if offsets:
        return e, dict(
            seconds=times['start'],
            times=times,
            trace=[],
            iterations=e.optimizer['iterations'],
            converged=e.optimizer['converged'],
            ratio={},
        )

    degree = sum(np.bincount(E.ravel(), minlength=n) for E in obs.values())
    mean = degree.mean() + 1.0
    unit = np.repeat(np.sqrt((degree + 1.0) / mean), w)
    unit_b = np.sqrt([max(1.0, len(obs[m]) / mean) for m in orders])
    buffers = {m: np.empty(len(draws[m].E)) for m in orders}
    layer = {m: Layer(n, r, m, 1, h, tol, 4.5, r >= 3, 0.1) for m in orders}
    zero = {m: np.zeros(len(draws[m].E), bool) for m in orders}
    off = {m: np.zeros(len(draws[m].E)) for m in orders}
    P = {m: obs[m].astype(np.int32) for m in orders}
    one = {
        m: (np.ones(len(P[m]), bool), np.zeros(len(P[m]), bool), np.zeros(len(P[m])), np.full(len(P[m]), -1.0))
        for m in orders
    }

    def anchor(theta, beta):
        """Slopes of T by regression of gradients over the draws, and the variance ratios of the sampled part."""
        maps = []
        ratio = {}
        for ms in groups:
            A = np.zeros((r, r + 1, r + 1))
            B = np.zeros((r, r + 1))
            for m in ms:
                ratio[m] = match(theta, phi0[m], beta[m], gamma0[m], draws[m].E, draws[m].w, target, A, B)
            if target == TRIADIC and ms == (2,):
                maps.append((np.eye(r), np.zeros(r)))
                continue
            S = np.array([np.linalg.solve(A[q] + 1e-9 * np.trace(A[q]) * np.eye(r + 1), B[q]) for q in range(r)])
            maps.append((S[:, :r], S[:, r]))
        return dict(theta=theta.copy(), maps=maps, shift={m: gamma0[m] - beta[m] for m in orders}), ratio

    def change(a, theta):
        """T(theta) - T(theta at the anchor) for every group."""
        d = theta - a['theta']
        square = theta[:, 1:] ** 2 - a['theta'][:, 1:] ** 2
        return [np.c_[d[:, 0] + square @ b, d[:, 1:] @ M] for M, b in a['maps']]

    def backward(a, theta, gs):
        out = np.zeros((n, w))
        for (M, b), g in zip(a['maps'], gs):
            out[:, 0] += g[:, 0]
            out[:, 1:] += g[:, 1:] @ M.T + 2 * g[:, :1] * theta[:, 1:] * b
        return out

    # Exact sum of the working model to second order around phi0: value, gradient, and products with its Hessian.
    exact = {}

    def expand(m):
        layer[m].select(phi0[m])
        logz, gz = layer[m].value(phi0[m])
        C = np.exp(gamma0[m] + logz)
        exact[m] = (C, C * gz)
        edge_scores(phi0[m], draws[m].E64, 1.0, buffers[m])
        draws[m].W = draws[m].w * np.exp(gamma0[m] + buffers[m])

    for m in orders:
        expand(m)

    def curvature(m, v):
        e = 1e-4 / max(np.abs(v).max(), 1e-12)
        (lp, gp), (lm, gm) = layer[m].value(phi0[m] + e * v), layer[m].value(phi0[m] - e * v)
        return (np.exp(gamma0[m] + lp) * gp - np.exp(gamma0[m] + lm) * gm) / (2 * e)

    # No vertex moves more than `reach` standard errors from the starting value.
    square = np.zeros(w)
    members = sum(slopes(theta, beta[m], draws[m].E, draws[m].w, target, square) for m in orders)
    se = 1 / np.sqrt((degree[:, None] + 1.0) * square / members + ridge * np.r_[0.0, np.ones(r)])
    centre = theta.copy()
    room = (reach * se).ravel()

    trace = []
    nit = 0
    converged = False
    for k in range(outer):
        if (
            target == TRIADIC
        ):  # the pairs of this model have the product form: their working model is the current value itself
            phi0[2] = theta.copy()
            gamma0[2] = beta[2]
            draws[2] = D = Draws(theta, 2, budget[2], seed, 26 + k)
            buffers[2] = np.empty(len(D.E))
            zero[2] = np.zeros(len(D.E), bool)
            off[2] = np.zeros(len(D.E))
            expand(2)
        a, ratio = anchor(theta, beta)
        centre = theta.copy()

        def objective(x):
            th = (x[:dim] / unit).reshape(n, w)
            th = th - th.mean(0)
            b = x[dim:] / unit_b
            g = np.zeros((n, w))
            gb = np.zeros(len(orders))
            value = 0.0
            vs = change(a, th)
            gs = [np.zeros((n, w)) for _ in groups]
            for j, m in enumerate(orders):
                v, gf = vs[group[m]], gs[group[m]]
                yes, no, o, minus = one[m]
                D = draws[m]
                c, s = target_loss(th, b[j], D.E, zero[m], off[m], D.w, target, g)
                value += c
                gb[j] += s
                for y, u in ((yes, None), (no, minus)):
                    c, s = target_loss(th, b[j], P[m], y, o, u, target, g)
                    value += c
                    gb[j] += s
                t = b[j] + a['shift'][m] - gamma0[m]
                C, gC = exact[m]
                Hv = curvature(m, v)
                lin = float((gC * v).sum())
                value += C * (t + 0.5 * t * t) + lin * (1 + t) + 0.5 * float((Hv * v).sum())
                gb[j] += C * (1 + t) + lin
                gf += (1 + t) * gC + Hv
                c, s = expansion(phi0[m], v, t, D.E64, D.W, gf)
                value -= c
                gb[j] -= s
            g += backward(a, th, gs)
            value += 0.5 * ridge * float((th[:, 1:] ** 2).sum())
            g[:, 1:] += ridge * th[:, 1:]
            g -= g.mean(0)
            return value / total, np.r_[g.ravel() / unit, gb / unit_b] / total

        x = np.r_[
            np.clip(theta.ravel(), centre.ravel() - room, centre.ravel() + room) * unit,
            [beta[m] for m in orders] * unit_b,
        ]
        bounds = [(max(-6.0, t - h) * u, min(6.0, t + h) * u) for t, h, u in zip(centre.ravel(), room, unit)] + [
            (None, None)
        ] * len(orders)
        res = minimize(
            objective,
            x,
            jac=True,
            method='L-BFGS-B',
            bounds=bounds,
            options=dict(maxiter=inner, ftol=1e-10, gtol=3e-6),
        )
        new = (res.x[:dim] / unit).reshape(n, w)
        edge = int((np.abs(new - centre).ravel() > 0.999 * room).sum())
        new -= new.mean(0)
        move = float(np.sqrt(((new - theta) ** 2).sum(1).mean()))
        nit += res.nit
        theta, beta = new, dict(zip(orders, res.x[dim:] / unit_b))
        trace.append((round(move, 4), int(res.nit), edge))
        if move < stop:
            converged = True
            break
    times['total'] = perf_counter() - clock
    return Estimate(theta, beta, {}, target), dict(
        seconds=times['total'],
        times=times,
        trace=trace,
        iterations=nit,
        converged=converged,
        ratio={m: tuple(round(v, 3) for v in t) for m, t in ratio.items()},
    )


def orientation(phi, layers, target, seed, angles=48, size=6000):
    """The inner product does not change under rotations and reflections, this target does: take the best of a grid of them."""
    rng = rng_for(seed, 25)
    part = {}
    for m, layer in layers.items():
        ((E, y, o, _),) = layer()
        if m > 2:
            i = np.sort(rng.choice(len(E), min(size, len(E)), replace=False))
            part[m] = E[i], y[i], o[i]

    def loss(theta):
        total = 0.0
        for E, y, o in part.values():
            eta = scores(theta, E, target) + o
            b = -np.median(eta)
            for _ in range(30):
                p = expit(b + eta)
                step = (y.sum() - p.sum()) / max((p * (1 - p)).sum(), 1e-8)
                b += np.clip(step, -1.0, 1.0)
                if abs(step) < 1e-6:
                    break
            total += np.logaddexp(0.0, np.where(y, -1.0, 1.0) * (b + eta)).sum()
        return total

    best = None
    for flip in (1.0, -1.0):
        for t in 2 * np.pi * np.arange(angles) / angles:
            Q = np.array([[np.cos(t), -np.sin(t)], [flip * np.sin(t), flip * np.cos(t)]])
            theta = np.c_[phi[:, 0], phi[:, 1:] @ Q]
            v = loss(theta)
            if best is None or v < best[0]:
                best = v, theta
    return best[1]


def keys(E, n):
    """One integer per row, distinct while n^m < 2^63."""
    k = np.zeros(len(E), np.int64)
    for j in range(E.shape[1]):
        k = k * n + E[:, j]
    return k


def proposal_probabilities(phi, E, m, seed):
    """Probabilities of the rows of E under the proposal of `Draws`."""
    return ProductProposal(phi[:, 0], phi[:, 1:], m, rng_for(seed, 21, m), h=m).probabilities(E)
