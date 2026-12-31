"""Lattice sums of polynomial coefficients for the inner-product and squared-distance models.

For order m write s_e = sum alpha_i + c_m sum_{i<j} z_i'z_j. The sum over all possible hyperedges is
  sum_e log(1 + exp(beta + s_e)) = sum_{q>=1} (-1)^{q-1}/q  x^q Z_q,   x = exp(beta), Z_q = sum_e exp(q s_e).
Z_q is an average over a Gaussian vector of coefficients of polynomials, the elementary symmetric polynomials of the joining
odds (Proposition 1 with alpha -> q alpha and c -> q c). The squared-distance model multiplies the terms |z_i|^2 by m
(`shift`). A lattice rule replaces the Gaussian average, and power sums give the coefficients and their gradients.
"""

from math import comb, lgamma, log, pi, sqrt
import numpy as np
from numba import njit

CH = 256
LARGE = 1e250


@njit(cache=True, fastmath=True)
def tables(theta, q, cq, h, kmax, shift=1.0):
    n, r = theta.shape[0], theta.shape[1] - 1
    base = np.empty(n)
    for i in range(n):
        s = 0.0
        for d in range(r):
            s += theta[i, d + 1] ** 2
        base[i] = np.exp(q * theta[i, 0] - 0.5 * cq * shift * s)
    w = 2 * kmax + 1
    T = np.empty((r, w, n))
    step = h * np.sqrt(cq)
    for d in range(r):
        for i in range(n):
            u = np.exp(step * theta[i, d + 1])
            v = 1.0 / u
            T[d, kmax, i] = 1.0
            a = b = 1.0
            for k in range(1, kmax + 1):
                a *= u
                b *= v
                T[d, kmax + k, i] = a
                T[d, kmax - k, i] = b
    return base, T


@njit(cache=True, fastmath=True)
def bounds(base, T, idx, stride):
    """log sum_i a_i(node) for each node, using every stride-th vertex."""
    r, w, n = T.shape
    kmax = w // 2
    out = np.empty(len(idx))
    for k in range(len(idx)):
        s = 0.0
        if r == 2:
            A = T[0, idx[k, 0] + kmax]
            B = T[1, idx[k, 1] + kmax]
            for i in range(0, n, stride):
                s += base[i] * A[i] * B[i]
        elif r == 4:
            A = T[0, idx[k, 0] + kmax]
            B = T[1, idx[k, 1] + kmax]
            C = T[2, idx[k, 2] + kmax]
            D = T[3, idx[k, 3] + kmax]
            for i in range(0, n, stride):
                s += base[i] * A[i] * B[i] * C[i] * D[i]
        else:
            for i in range(0, n, stride):
                a = base[i]
                for d in range(r):
                    a *= T[d, idx[k, d] + kmax, i]
                s += a
        out[k] = np.log(s * stride)
    return out


@njit(cache=True)
def heavy_products(xh, eL, m, full, incl):
    """Combine the light polynomial eL with the factors 1 + x of the heavy vertices.

    full receives e_0..e_m of all vertices; incl[k] receives e_{m-1} without heavy vertex k. All terms are positive.
    """
    H = len(xh)
    P = np.zeros((H + 1, m + 1))
    S = np.zeros((H + 1, m + 1))
    P[0] = eL
    S[H, 0] = 1.0
    for k in range(H):
        P[k + 1, 0] = P[k, 0]
        for j in range(1, m + 1):
            P[k + 1, j] = P[k, j] + xh[k] * P[k, j - 1]
    for k in range(H - 1, -1, -1):
        S[k, 0] = 1.0
        for j in range(1, m + 1):
            S[k, j] = S[k + 1, j] + xh[k] * S[k + 1, j - 1]
    full[:] = P[H]
    for k in range(H):
        s = 0.0
        for j in range(m):
            s += P[k, j] * S[k + 1, m - 1 - j]
        incl[k] = s


@njit(cache=True, fastmath=True)
def power_sums(x, m, ps):
    n = len(x)
    y = np.empty(CH)
    ps[:] = 0.0
    big = 0.0
    for i0 in range(0, n, CH):
        b = min(CH, n - i0)
        xx = x[i0 : i0 + b]
        s = 0.0
        for i in range(b):
            y[i] = xx[i]
            s += xx[i]
            big = max(big, xx[i])
        ps[1] += s
        for j in range(2, m + 1):
            s = 0.0
            for i in range(b):
                y[i] *= xx[i]
                s += y[i]
            ps[j] += s
    return big


@njit(cache=True, fastmath=True)
def newton(ps, m, e):
    """e_j / ps[1]^j from power sums."""
    ip = 1.0 / ps[1]
    z = ip
    for j in range(2, m + 1):
        z *= ip
        ps[j] *= z
    p = ps[1]
    ps[1] = 1.0
    e[0] = 1.0
    for j in range(1, m + 1):
        s = 0.0
        sg = 1.0
        for l in range(1, j + 1):
            s += sg * e[j - l] * ps[l]
            sg = -sg
        e[j] = s / j
    return p


@njit(cache=True, fastmath=True)
def fill(x, base, T, k0, kmax):
    r, w, n = T.shape
    for i0 in range(0, n, CH):
        b = min(CH, n - i0)
        xx = x[i0 : i0 + b]
        c0 = base[i0 : i0 + b]
        A = T[0, k0[0] + kmax, i0 : i0 + b]
        if r == 1:
            for i in range(b):
                xx[i] = c0[i] * A[i]
            continue
        B = T[1, k0[1] + kmax, i0 : i0 + b]
        if r == 4:
            C = T[2, k0[2] + kmax, i0 : i0 + b]
            D = T[3, k0[3] + kmax, i0 : i0 + b]
            for i in range(b):
                xx[i] = (c0[i] * A[i]) * (B[i] * C[i]) * D[i]
        else:
            for i in range(b):
                xx[i] = c0[i] * A[i] * B[i]
            for d in range(2, r):
                C = T[d, k0[d] + kmax, i0 : i0 + b]
                for i in range(b):
                    xx[i] *= C[i]


@njit(cache=True, fastmath=True)
def scaled(x, m, umax, ps, e, eL, hid, hx, hinc, big):
    """Returns scale p and number of heavy vertices; e holds e_j / p^j of all vertices.

    A vertex is heavy when its value exceeds umax times the sum over the light ones. Heavy entries of x are set to zero.
    """
    H = 0
    if big > umax * ps[1]:
        n = len(x)
        while big > umax * ps[1] and H < len(hid):
            # Remove everything above the current threshold, then refresh the sums over the light vertices.
            cut = umax * ps[1]
            for i in range(n):
                if x[i] > cut and H < len(hid):
                    hid[H] = i
                    hx[H] = x[i]
                    x[i] = 0.0
                    H += 1
            big = power_sums(x, m, ps)
            if ps[1] == 0.0:
                break
    if H == 0:
        return newton(ps, m, e), 0
    if ps[1] > 0.0:
        p = newton(ps, m, eL)
    else:
        p = hx[:H].max()
        eL[:] = 0.0
        eL[0] = 1.0
    top = hx[:H].max() * LARGE ** (-1.0 / m)
    if p < top:  # heavy values this far above the light sum: use a larger unit
        f = 1.0
        for j in range(1, m + 1):
            f *= p / top
            eL[j] *= f
        p = top
    heavy_products(hx[:H] / p, eL, m, e, hinc[:H])
    return p, H


@njit(cache=True, fastmath=True)
def polynomial(x, m, umax, ps, e, eL, hid, hx, hinc):
    """As `scaled`, whose powers of x may overflow at a distant trial point: such values are divided by their maximum first."""
    big = power_sums(x, m, ps)
    if big <= LARGE ** (1.0 / m):
        return scaled(x, m, umax, ps, e, eL, hid, hx, hinc, big)
    x /= big
    p, H = scaled(x, m, umax, ps, e, eL, hid, hx, hinc, power_sums(x, m, ps))
    x *= big
    hx[:H] *= big
    return p * big, H


@njit(cache=True, fastmath=True)
def log_masses(base, T, idx, m, umax):
    """log e_m(a(node))."""
    n = T.shape[2]
    kmax = T.shape[1] // 2
    out = np.empty(len(idx))
    x = np.empty(n)
    ps = np.empty(m + 1)
    e = np.empty(m + 1)
    eL = np.empty(m + 1)
    hid = np.empty(n, np.int64)
    hx = np.empty(n)
    hinc = np.empty(n)
    for k in range(len(idx)):
        fill(x, base, T, idx[k], kmax)
        p, H = polynomial(x, m, umax, ps, e, eL, hid, hx, hinc)
        out[k] = np.log(e[m]) + m * np.log(p)
    return out


@njit(cache=True, fastmath=True)
def mass_and_gradient(base, T, idx, logw, m, zeta, ref, G, umax):
    """Adds sum_k exp(logw_k - ref) e_m(a_k) {incl_i(k), incl_i(k) zeta_k} to G (r+1, n); returns the total mass."""
    r, w, n = T.shape
    kmax = w // 2
    x = np.empty(n)
    t = np.empty(CH)
    y = np.empty(CH)
    ps = np.empty(m + 1)
    e = np.empty(m + 1)
    eL = np.empty(m + 1)
    hid = np.empty(n, np.int64)
    hx = np.empty(n)
    hinc = np.empty(n)
    total = 0.0
    heavy = 0
    for k in range(len(idx)):
        fill(x, base, T, idx[k], kmax)
        p, H = polynomial(x, m, umax, ps, e, eL, hid, hx, hinc)
        heavy += H
        f = np.exp(logw[k] - ref + m * np.log(p))
        total += f * e[m]
        ip = 1.0 / p
        f *= ip
        for i0 in range(0, n, CH):
            b = min(CH, n - i0)
            xx = x[i0 : i0 + b]
            # e_{m-1} without vertex i: divide the full polynomial by 1 + x_i (stable because x_i is light).
            for i in range(b):
                y[i] = xx[i] * ip
                t[i] = 1.0
            for j in range(1, m):
                ej = e[j]
                for i in range(b):
                    t[i] = ej - y[i] * t[i]
            g0 = G[0, i0 : i0 + b]
            for i in range(b):
                t[i] *= f * xx[i]
                g0[i] += t[i]
            if r == 4:
                a1 = zeta[k, 0]
                a2 = zeta[k, 1]
                a3 = zeta[k, 2]
                a4 = zeta[k, 3]
                g1 = G[1, i0 : i0 + b]
                g2 = G[2, i0 : i0 + b]
                g3 = G[3, i0 : i0 + b]
                g4 = G[4, i0 : i0 + b]
                for i in range(b):
                    g1[i] += a1 * t[i]
                    g2[i] += a2 * t[i]
                    g3[i] += a3 * t[i]
                    g4[i] += a4 * t[i]
            else:
                for d in range(r):
                    zd = zeta[k, d]
                    gd = G[d + 1, i0 : i0 + b]
                    for i in range(b):
                        gd[i] += zd * t[i]
        for a in range(H):
            v = f * hx[a] * hinc[a]
            i = hid[a]
            G[0, i] += v
            for d in range(r):
                G[d + 1, i] += v * zeta[k, d]
    return total, heavy


@njit(cache=True, fastmath=True)
def present(theta, E, g, shift=1.0):
    """Sum of s_e over the present hyperedges; adds its gradient to g (n, r+1)."""
    n, w = theta.shape
    r = w - 1
    N, m = E.shape
    c = 1 / np.sqrt(r * m * (m - 1) / 2)
    s = 0.0
    t = np.empty(r)
    for e in range(N):
        for d in range(r):
            t[d] = 0.0
        q = 0.0
        for l in range(m):
            i = E[e, l]
            s += theta[i, 0]
            for d in range(r):
                v = theta[i, d + 1]
                t[d] += v
                q += v * v
        a = 0.0
        for d in range(r):
            a += t[d] * t[d]
        s += 0.5 * c * (a - shift * q)
        for l in range(m):
            i = E[e, l]
            g[i, 0] += 1.0
            for d in range(r):
                g[i, d + 1] += c * (t[d] - shift * theta[i, d + 1])
    return s


def lattice(r, radius, h, even):
    """Integer points k with |h k| <= radius; for even=True only points with even coordinate sum (D_r)."""
    K = int(radius / h)
    g = np.stack(np.meshgrid(*[np.arange(-K, K + 1)] * r, indexing="ij"), -1).reshape(-1, r)
    g = g[(g**2).sum(1) * h * h <= radius * radius]
    if even:
        g = g[g.sum(1) % 2 == 0]
    return g.astype(np.int64)


class Layer:
    """Z_q of one order with a fixed set of lattice nodes chosen at the parameters given to `select`."""

    def __init__(self, n, r, m, q, h, tol, tail, even, umax, shift=1.0):
        self.n, self.r, self.m, self.q, self.h, self.tol, self.tail = n, r, m, q, h, tol, tail
        self.even, self.umax, self.shift = even, umax, float(shift)
        self.cq = q / sqrt(r * comb(m, 2))
        self.logcell = r * log(h / sqrt(2 * pi)) + (log(2) if even else 0.0)
        self.evaluated = 0

    def select(self, theta, stride=1):
        z = theta[:, 1:]
        # The Gaussian vector given e is N(sqrt(cq) sum z_i, I): bound the sum by the m longest vectors.
        reach = sqrt(self.cq) * np.sort(np.linalg.norm(z, axis=1))[-self.m :].sum()
        idx = lattice(self.r, reach + self.tail, self.h, self.even)
        self.kmax = int(np.abs(idx).max())
        base, T = tables(theta, self.q, self.cq, self.h, self.kmax, self.shift)
        lb = self.m * bounds(base, T, idx, stride) - lgamma(self.m + 1)  # Maclaurin upper bound of log e_m
        lb -= 0.5 * self.h**2 * (idx**2).sum(1)
        # lb bounds the log mass from above. Exact masses of the leading nodes give a level below which
        # the bound alone justifies dropping a node. The exact masses of the rest decide.
        top = np.argsort(-lb)[: max(32, len(lb) // 50)]
        gauss = -0.5 * self.h**2 * (idx**2).sum(1)
        level = (log_masses(base, T, idx[top], self.m, self.umax) + gauss[top]).max()
        near = np.flatnonzero(lb >= level + log(self.tol))
        mass = log_masses(base, T, idx[near], self.m, self.umax) + gauss[near]
        top = mass.max()
        keep = near[mass >= top + log(self.tol)]
        self.dropped = float(np.exp(mass[mass < top + log(self.tol)] - top).sum() / np.exp(mass - top).sum())
        self.candidates = len(idx), len(near)
        self.idx = idx[keep]
        self.kmax = int(np.abs(self.idx).max())
        self.zeta = sqrt(self.cq) * self.h * self.idx
        self.logw = -0.5 * self.h**2 * (self.idx**2).sum(1) + self.logcell
        self.ref = float(top) + self.logcell
        return self

    def value(self, theta):
        """log Z_q and its gradient (n, r+1) with respect to theta."""
        base, T = tables(theta, self.q, self.cq, self.h, self.kmax, self.shift)
        G = np.zeros((self.r + 1, self.n))
        total, fb = mass_and_gradient(base, T, self.idx, self.logw, self.m, self.zeta, self.ref, G, self.umax)
        G /= total
        g = np.empty((self.n, self.r + 1))
        g[:, 0] = self.q * G[0]
        for d in range(self.r):
            g[:, d + 1] = G[d + 1] - self.cq * self.shift * theta[:, d + 1] * G[0]
        self.evaluated += 1
        self.fallback = fb
        return log(total) + self.ref, g
