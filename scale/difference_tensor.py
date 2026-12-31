"""Difference sampling for the directed tensor model of the citation data.

For the pair of sizes k = (a, b), m = a + b, a possible hyperedge with tails T and heads H has probability
    p_e = s_k sigma(f_e),   f_e = sum_l x_el,   x_el = m^{-1/2} prod_{i in T} u_il prod_{j in H} v_jl,   s_k = sigma(b_k).
The sum of log(1 + odds_e) = -log(1 - p_e) over all possible hyperedges is split into
    sum_e s_k {1/2 + sum_l h(x_el)}   and   sum_e [-log(1 - p_e) - s_k {1/2 + sum_l h(x_el)}],   h(x) = sigma(x) - 1/2.
The first sum is computed. Every h(x_el) depends on one signed product, and powers of a product are products of powers: by
Mellin inversion on the line Re z = c with 1 < c < 3,
    h(x) = x/4 + sgn(x) (2 pi)^{-1} int Phi(z) |x|^z dt,   z = c + i t,   Phi(z) = int_0^inf {h(y) - y/4} y^{-z-1} dy,
and at every node z the sum over all possible hyperedges is the coefficient of x^a y^b in
prod_i {1 + x sgn(u_il)|u_il|^z + y sgn(v_il)|v_il|^z}. One pass over the vertices gives it for all pairs of sizes at once.
The trapezoid rule with J nodes replaces h by the function H tabulated below. The second sum is formed with the same H, so the
rule affects the variance only and never the mean. The second sum is estimated from draws of known probability
    q(e) = eps/N_k + (1 - eps) W(e)/sum W,   W(e) = prod_{i in T} (|u_i1 ... u_ir|^{2/r} + tau) prod_{j in H} (|v_j1 ... v_jr|^{2/r} + tau),
which favors hyperedges where several coordinates matter. With one coordinate the second sum has no first-order part.
"""

from math import factorial, pi, sqrt
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit

from scale.generate import rng_for
from scale.sampling import complete_batch
from scale.tensor import Objective, TensorEstimate, order, risk_size

CH = 256


# ---------------------------------------------------------------- the function of one product
class Mellin:
    """Nodes z_j = c + i j step, weights, and a table of H(x) - x/4 in log x for the draws."""

    def __init__(self, c=2.0, period=20.0, top=6.0, low=-30.0, high=26.0, grid=0.004):
        self.c = c
        self.step = 2 * pi / period
        self.t = np.arange(int(np.ceil(top / self.step)) + 1) * self.step
        self.z = c + 1j * self.t
        L = np.arange(-45.0, 45.0, 0.01)
        y = np.exp(L)
        with np.errstate(over="ignore"):
            f = np.where(y < 0.05, -(y**3) / 48 + y**5 / 480 - 17 * y**7 / 80640, 0.5 * np.tanh(y / 2) - y / 4)
        phi = np.array([(f * np.exp(-z * L)).sum() * 0.01 for z in self.z])
        self.weight = phi * self.step / (2 * pi) * np.where(self.t == 0, 1.0, 2.0)
        self.low, self.grid = low, grid
        L = np.arange(low, high + grid, grid)
        self.value = np.zeros(len(L))
        self.slope = np.zeros(len(L))  # x = exp(L): H - x/4 and its derivative in L
        for z, w in zip(self.z, self.weight):
            v = w * np.exp(z * L)
            self.value += v.real
            self.slope += (z * v).real


# ---------------------------------------------------------------- sums over all possible hyperedges at one node
@njit(cache=True, fastmath=True)
def _powers(tr, ti, hr, hi, A, B, P, Q):
    n = len(tr)
    xr = np.empty(CH)
    xi = np.empty(CH)
    yr = np.empty(CH)
    yi = np.empty(CH)
    P[:] = 0.0
    Q[:] = 0.0
    for i0 in range(0, n, CH):
        b = min(CH, n - i0)
        a1 = tr[i0 : i0 + b]
        a2 = ti[i0 : i0 + b]
        b1 = hr[i0 : i0 + b]
        b2 = hi[i0 : i0 + b]
        for i in range(b):
            xr[i] = 1.0
            xi[i] = 0.0
        for a in range(A + 1):
            for i in range(b):
                yr[i] = xr[i]
                yi[i] = xi[i]
            for c in range(B + 1):
                s = 0.0
                u = 0.0
                for i in range(b):
                    s += yr[i]
                    u += yi[i]
                P[a, c] += s
                Q[a, c] += u
                if c < B:
                    for i in range(b):
                        g = yr[i] * b1[i] - yi[i] * b2[i]
                        yi[i] = yr[i] * b2[i] + yi[i] * b1[i]
                        yr[i] = g
            if a < A:
                for i in range(b):
                    g = xr[i] * a1[i] - xi[i] * a2[i]
                    xi[i] = xr[i] * a2[i] + xi[i] * a1[i]
                    xr[i] = g


@njit(cache=True)
def _exponential(P, A, B, C):
    """Coefficients of exp(sum C P x^a y^b), the product over the vertices."""
    E = np.zeros((A + 1, B + 1), np.complex128)
    L = C * P
    E[0, 0] = 1.0
    for a in range(A + 1):
        for b in range(B + 1):
            s = 0j
            if a:
                for i in range(1, a + 1):
                    for j in range(b + 1):
                        s += i * L[i, j] * E[a - i, b - j]
                E[a, b] = s / a
            elif b:
                for j in range(1, b + 1):
                    s += j * L[0, j] * E[0, b - j]
                E[a, b] = s / b
    return E


@njit(cache=True, fastmath=True)
def _without(tr, ti, hr, hi, A, B, Er, Ei, Sr, Si, gt, ht, gh, hh):
    """Gradient of sum S[a, b] E[a, b] in t and h: the coefficients without vertex i come from dividing by 1 + x t_i + y h_i."""
    n = len(tr)
    Wr = np.empty((A + 1, B + 1, CH))
    Wi = np.empty((A + 1, B + 1, CH))
    for i0 in range(0, n, CH):
        b = min(CH, n - i0)
        a1 = tr[i0 : i0 + b]
        a2 = ti[i0 : i0 + b]
        b1 = hr[i0 : i0 + b]
        b2 = hi[i0 : i0 + b]
        p = gt[i0 : i0 + b]
        q = ht[i0 : i0 + b]
        u = gh[i0 : i0 + b]
        v = hh[i0 : i0 + b]
        for i in range(b):
            p[i] = 0.0
            q[i] = 0.0
            u[i] = 0.0
            v[i] = 0.0
        for a in range(A + 1):
            for c in range(B + 1):
                if a == A and c == B:
                    continue
                w = Wr[a, c]
                x = Wi[a, c]
                er = Er[a, c]
                ei = Ei[a, c]
                for i in range(b):
                    w[i] = er
                    x[i] = ei
                if a:
                    y = Wr[a - 1, c]
                    z = Wi[a - 1, c]
                    for i in range(b):
                        w[i] -= a1[i] * y[i] - a2[i] * z[i]
                        x[i] -= a1[i] * z[i] + a2[i] * y[i]
                if c:
                    y = Wr[a, c - 1]
                    z = Wi[a, c - 1]
                    for i in range(b):
                        w[i] -= b1[i] * y[i] - b2[i] * z[i]
                        x[i] -= b1[i] * z[i] + b2[i] * y[i]
                if a < A and (Sr[a + 1, c] != 0.0 or Si[a + 1, c] != 0.0):
                    sr = Sr[a + 1, c]
                    si = Si[a + 1, c]
                    for i in range(b):
                        p[i] += sr * w[i] - si * x[i]
                        q[i] += sr * x[i] + si * w[i]
                if c < B and (Sr[a, c + 1] != 0.0 or Si[a, c + 1] != 0.0):
                    sr = Sr[a, c + 1]
                    si = Si[a, c + 1]
                    for i in range(b):
                        u[i] += sr * w[i] - si * x[i]
                        v[i] += sr * x[i] + si * w[i]


@njit(cache=True, fastmath=True)
def _start(x, c, step, T, U, D, V, lift):
    """sgn(x)|x|^c, |x|^{c-1}/lift and the unit phase of one step."""
    for i in range(len(x)):
        a = abs(x[i])
        l = np.log(max(a, 1e-300))
        T[i] = np.sign(x[i]) * np.exp(c * l) / lift
        D[i] = np.exp((c - 1) * l) / lift
        U[i] = np.cos(step * l)
        V[i] = np.sin(step * l)


@njit(cache=True, fastmath=True)
def _turn(R, I, U, V):
    for i in range(len(R)):
        g = R[i] * U[i] - I[i] * V[i]
        I[i] = R[i] * V[i] + I[i] * U[i]
        R[i] = g


@njit(cache=True, fastmath=True)
def _add(g, D, C, S, a, b, x, y):
    """g += Re{(a + ib) D (C + iS) (x + iy)}"""
    for i in range(len(g)):
        p = C[i] * x[i] - S[i] * y[i]
        q = C[i] * y[i] + S[i] * x[i]
        g[i] += D[i] * (a * p - b * q)


class Known:
    """sum_e s_k {1/2 + sum_l H(x_el)} over all possible hyperedges for every pair of sizes, with its gradient."""

    def __init__(self, n, r, keys, mellin):
        self.n, self.r, self.keys, self.mellin = n, r, keys, mellin
        self.A = A = max(k[0] for k in keys)
        self.B = B = max(k[1] for k in keys)
        self.C = np.array(
            [
                [
                    0.0 if a + b == 0 else (-1) ** (a + b - 1) * factorial(a + b - 1) / factorial(a) / factorial(b)
                    for b in range(B + 1)
                ]
                for a in range(A + 1)
            ]
        )
        self.size = np.array([float(risk_size(n, k)) for k in keys])

    def node(self, tr, ti, z, weight, s, out):
        """Adds weight * m^{-z/2} * coefficient to `out` by pair of sizes; returns its gradient in the 2n factors."""
        n, A, B = self.n, self.A, self.B
        P = np.empty((A + 1, B + 1))
        Q = np.empty((A + 1, B + 1))
        _powers(tr[:n], ti[:n], tr[n:], ti[n:], A, B, P, Q)
        E = _exponential(P + 1j * Q, A, B, self.C)
        S = np.zeros((A + 1, B + 1), complex)
        for i, k in enumerate(self.keys):
            c = weight * order(k) ** (-z / 2) * self.scale[0] ** k[0] * self.scale[1] ** k[1]
            out[i] += (c * E[k]).real
            S[k] = s[i] * c
        g = [np.empty(n) for _ in range(4)]
        _without(
            tr[:n], ti[:n], tr[n:], ti[n:], A, B, E.real.copy(), E.imag.copy(), S.real.copy(), S.imag.copy(), *g
        )
        return np.r_[g[0], g[2]], np.r_[g[1], g[3]]

    def __call__(self, w, s, grad):
        n = self.n
        M = self.mellin
        out = self.size / 2
        for l in range(self.r):
            x = np.ascontiguousarray(w[:, l])
            g = np.zeros(2 * n)
            for power, zs, weights in ((1.0, [1.0], [0.25]), (M.c, M.z, M.weight)):  # the term x/4 and the nodes
                a = np.abs(x) ** power
                self.scale = np.maximum([a[:n].sum(), a[n:].sum()], 1e-300)
                lift = np.repeat(self.scale, n)
                R = np.empty(2 * n)
                U = np.empty(2 * n)
                D = np.empty(2 * n)
                V = np.empty(2 * n)
                for side in (slice(0, n), slice(n, 2 * n)):
                    _start(x[side], power, M.step, R[side], U[side], D[side], V[side], lift[side.start])
                I = np.zeros(2 * n)
                C = np.ones(2 * n)
                S = np.zeros(2 * n)
                for j, (z, c) in enumerate(zip(zs, weights)):
                    p, q = self.node(R, I, z, c, s, out)
                    z = complex(z)
                    _add(g, D, C, S, z.real, z.imag, p, q)
                    if j + 1 < len(zs):
                        _turn(R, I, U, V)
                        _turn(C, S, U, V)
            grad[:, l] += g
        return float(s @ out), out


# ---------------------------------------------------------------- draws
@njit(cache=True, fastmath=True)
def suffixes(t, h, A, B, T):
    """T[i, a, b]: coefficient of x^a y^b in the product of 1 + x t_j + y h_j over j >= i."""
    n = len(t)
    T[n] = 0.0
    T[n, 0, 0] = 1.0
    for i in range(n - 1, -1, -1):
        for a in range(A + 1):
            for b in range(B + 1):
                T[i, a, b] = (
                    T[i + 1, a, b]
                    + (t[i] * T[i + 1, a - 1, b] if a else 0.0)
                    + (h[i] * T[i + 1, a, b - 1] if b else 0.0)
                )


@njit(cache=True)
def _draw(T, t, h, a0, b0, U):
    n = len(t)
    out = np.empty((len(U), a0 + b0), np.int32)
    for row in range(len(U)):
        a, b, i = a0, b0, 0
        for step in range(a0 + b0):
            goal = T[i, a, b] * (1 - U[row, 2 * step])
            lo, hi = i, n  # last l whose suffix still holds the goal
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if T[mid, a, b] >= goal:
                    lo = mid
                else:
                    hi = mid
            x = t[lo] * T[lo + 1, a - 1, b] if a else 0.0
            y = h[lo] * T[lo + 1, a, b - 1] if b else 0.0
            if U[row, 2 * step + 1] * (x + y) < x:
                out[row, a0 - a] = lo
                a -= 1
            else:
                out[row, a0 + b0 - b] = lo + n
                b -= 1
            i = lo + 1
    return out


@njit(cache=True)
def _log_product(lx, E):
    out = np.zeros(len(E))
    for j in range(len(E)):
        for i in E[j]:
            out[j] += lx[i]
    return out


class CrossProposal:
    def __init__(self, w, A, B, tau=0.1, epsilon=0.5):
        self.n = len(w) // 2
        self.epsilon = epsilon
        self.x = np.abs(w).prod(1) ** (2 / w.shape[1]) + tau
        self.T = np.empty((self.n + 1, A + 1, B + 1))
        suffixes(self.x[: self.n], self.x[self.n :], A, B, self.T)

    def draw(self, rng, key, count):
        a, b = key
        n = self.n
        m = a + b
        plain = rng.binomial(count, self.epsilon)
        E = complete_batch(n, m, np.empty((plain, 0), np.int32), rng)  # uniform m-sets, split at random
        E = np.take_along_axis(E, np.argsort(rng.random(E.shape), axis=1), axis=1)
        E[:, a:] += n
        E = np.concatenate(
            (_draw(self.T, self.x[:n], self.x[n:], a, b, rng.random((count - plain, 2 * m))), E.astype(np.int32))
        )
        E[:, :a].sort(axis=1)
        E[:, a:].sort(axis=1)
        return E

    def probabilities(self, key, E):
        return (1 - self.epsilon) * np.exp(_log_product(np.log(self.x), E)) / self.T[
            0, key[0], key[1]
        ] + self.epsilon / float(risk_size(self.n, key))


def make_draws(proposal, observed, gamma, seed, stage):
    out = {}
    for k in sorted(observed):
        count = int(np.ceil(gamma * len(observed[k])))
        E = proposal.draw(rng_for(seed, stage, *k), k, count)
        E, times = np.unique(E, axis=0, return_counts=True)
        out[k] = np.ascontiguousarray(E, np.int32), times / (count * proposal.probabilities(k, E))
    return out


# ---------------------------------------------------------------- the present hyperedges and the sampled remainder
@njit(cache=True)
def _layer(w, s, E, weight, value, slope, low, grid, present, grad, square):
    """present: -sum log odds. Otherwise the weighted sum of the remainder. Returns the value and its derivative in s.
    `square` receives the sum over members and coordinates of the squared gradient, weighted by weight^2, and that of the information.
    """
    m, r = E.shape[1], w.shape[1]
    z = 1 / sqrt(m)
    pre = np.ones((m + 1, r))
    total = 0.0
    ds = 0.0
    dH = np.zeros(r)
    top = len(value) - 2
    for j in range(len(E)):
        f = 0.0
        for l in range(r):
            for i in range(m):
                pre[i + 1, l] = pre[i, l] * w[E[j, i], l]
            f += pre[m, l]
        f *= z
        g = 1 / (1 + np.exp(-f))
        o = 1 / (1 + np.exp(f))
        q = 1 - s * g
        v = 1.0
        if present:
            total -= np.log(s) - np.logaddexp(0.0, -f) - np.log(q)
            ds -= 1 / s + g / q
            df = -(o + s * g * o / q)
        else:
            H = 0.5
            for l in range(r):
                x = pre[m, l] * z
                a = abs(x)
                at = (np.log(max(a, 1e-300)) - low) / grid
                if at <= 0:
                    H += x / 4
                    dH[l] = 0.25
                    continue
                i = min(int(at), top)
                d = at - i
                e = 1 - d  # cubic Hermite interpolation in log|x|
                p0, p1, m0, m1 = value[i], value[i + 1], slope[i] * grid, slope[i + 1] * grid
                h = (1 + 2 * d) * e * e * p0 + d * e * e * m0 + d * d * (3 - 2 * d) * p1 - d * d * e * m1
                k = (6 * d * e * (p1 - p0) + e * (1 - 3 * d) * m0 + d * (3 * d - 2) * m1) / grid
                H += x / 4 + (h if x > 0 else -h)
                dH[l] = 0.25 + k / a
            v = weight[j]
            total += v * (-np.log1p(-s * g) - s * H)
            ds += v * (g / q - H)
            df = v * s * g * o / q
        for l in range(r):
            suffix = 1.0
            c = (df if present else df - v * s * dH[l]) * z
            full = df * z
            for i in range(m - 1, -1, -1):
                y = pre[i, l] * suffix
                grad[E[j, i], l] += c * y
                square[0] += (c * y) ** 2
                square[1] += (o * z * y) ** 2 * s * g * v
                square[2] += (full * y) ** 2
                suffix *= w[E[j, i], l]
    return total, ds


class DifferenceObjective(Objective):
    """Penalized negative log likelihood with the known sum computed and the remainder sampled."""

    def __init__(self, n, r, observed, draws, ridge, layer_ridge, mellin, fraction=1.0):
        super().__init__(n, (2 * n, r), {k: None for k in sorted(observed)}, ridge, layer_ridge)
        self.E = {k: np.ascontiguousarray(observed[k], np.int32) for k in self.keys}
        self.draws = draws
        self.mellin = mellin
        self.fraction = fraction
        self.known = Known(n, r, self.keys, mellin)

    def table(self):
        M = self.mellin
        return M.value, M.slope, M.low, M.grid

    def normalizer(self, w, b, parts=False):
        """Estimate of sum_e log(1 + odds_e): value, gradient in w and derivative in b."""
        s = expit(b)
        g = np.zeros_like(w)
        known, ds = self.known(w, s, g)
        sampled = np.zeros(len(s))
        ds = ds.copy()
        square = np.zeros((len(s), 3))
        for i, k in enumerate(self.keys):
            sampled[i], e = _layer(w, s[i], *self.draws[k], *self.table(), False, g, square[i])
            ds[i] += e
        return (known, sampled, ds * s, square) if parts else (known + sampled.sum(), g, ds * s * (1 - s))

    def __call__(self, x):
        w, beta, d = self.unpack(x)
        w = np.ascontiguousarray(w)
        b = self.xmat @ beta + d - self.log_n
        s = expit(b)
        loss, grad, gb = (self.fraction * v for v in self.normalizer(w, b))
        square = np.zeros(3)
        for i, k in enumerate(self.keys):
            v, e = _layer(w, s[i], self.E[k], np.empty(0), *self.table(), True, grad, square)
            loss += v
            gb[i] += e * s[i] * (1 - s[i])
        loss += 0.5 * self.ridge * np.square(w).sum() + 0.5 * self.layer_ridge * (d @ d + beta[1:] @ beta[1:])
        grad += self.ridge * w
        trend = self.xmat.T @ gb
        trend[1:] += self.layer_ridge * beta[1:]
        return float(loss), np.r_[grad.ravel(), trend, gb + self.layer_ridge * d]


def fit_tensor(
    observed,
    n,
    w0,
    seed,
    gamma=4.0,
    *,
    ridge=1.0,
    layer_ridge=1.0,
    first=60,
    steps=4000,
    tau=0.1,
    epsilon=0.5,
    bound=6.0,
    ftol=1e-10,
    gtol=3e-6,
    mellin=None,
    fraction=1.0,
    verbose=False
):
    """`first` iterations on uniform draws, then maximization with draws made at the value reached.
    `fraction` is the share of all possible hyperedges that belong to the training data when some are held out at random.
    """
    clock = perf_counter()
    r = w0.shape[1]
    observed = {k: v for k, v in observed.items() if len(v)}
    total = sum(map(len, observed.values()))
    trace = []
    mellin = mellin or Mellin()
    A, B = max(k[0] for k in observed), max(k[1] for k in observed)
    degree = sum(np.bincount(E.ravel(), minlength=2 * n) for E in observed.values())
    mean = degree.mean() + 1
    x = None
    w = np.ascontiguousarray(w0)
    for k in range(2):
        t0 = perf_counter()
        draws = make_draws(CrossProposal(w, A, B, tau, epsilon if k else 1.0), observed, gamma, seed, 40 + k)
        drawn = perf_counter() - t0
        obj = DifferenceObjective(n, r, observed, draws, ridge, layer_ridge, mellin, fraction)
        if x is None:
            counts = np.array([len(observed[q]) for q in obj.keys])
            d = np.log(2 * counts / fraction)
            beta = np.zeros(obj.xmat.shape[1])
            beta[0] = d.mean()
            x = np.r_[w.ravel(), beta, d - beta[0]]
            unit = np.r_[
                np.repeat(np.sqrt((degree + 1) / mean), r),
                np.sqrt(np.maximum(1.0, np.r_[np.square(obj.xmat).T @ counts, counts] / mean)),
            ]
            limit = np.r_[np.full(obj.dim, bound), np.full(len(x) - obj.dim, 120.0)]

        def scaled(y):
            v, g = obj(y / unit)
            return v / total, g / unit / total

        res = minimize(
            scaled,
            np.clip(x, -limit, limit) * unit,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-limit * unit, limit * unit)),
            options=dict(maxiter=steps if k else first, maxfun=10**6, ftol=ftol, gtol=gtol, maxls=40),
        )
        new = res.x / unit
        move = float(np.sqrt(np.mean((new - x)[: obj.dim] ** 2)))
        x = new
        w = x[: obj.dim].reshape(-1, r).copy()
        trace.append(
            dict(
                round=k,
                iterations=int(res.nit),
                evaluations=int(res.nfev),
                objective=float(res.fun * total),
                move=move,
                draws=drawn,
                seconds=perf_counter() - t0,
                message=str(res.message),
                success=bool(res.success),
            )
        )
        if verbose:
            print(trace[-1], flush=True)
    w, beta, d = obj.unpack(x)
    info = dict(
        seconds=perf_counter() - clock,
        trace=trace,
        converged=trace[-1]["success"],
        bounds_hit=int((np.abs(x[: obj.dim]) > bound - 1e-9).sum()),
        objective=trace[-1]["objective"],
    )
    return TensorEstimate(n, w.copy(), beta, dict(zip(obj.keys, d)), info), info, obj
