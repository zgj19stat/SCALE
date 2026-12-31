"""Lattice sums for directed hyperedges with disjoint tails and heads.

theta stacks the tail rows (vertices 0..n-1) and the head rows (n..2n-1). Given the Gaussian vector, vertex i joins the
tail with odds t_i, the head with odds h_i, or neither, so the sum over all possible hyperedges with tail size a and
head size b is the coefficient of x^a y^b in prod_i (1 + x t_i + y h_i). Power sums of t_i^a h_i^b give it and its gradient.
"""

from math import comb, factorial, lgamma, log, pi, sqrt
import numpy as np
from numba import njit

from scale.lattice import CH, bounds, fill, lattice, tables


@njit(cache=True, fastmath=True)
def _powers(t, h, A, B, P):
    n = len(t)
    P[:] = 0.0
    bt = 0.0
    bh = 0.0
    y = np.empty(CH)
    x = np.empty(CH)
    for i0 in range(0, n, CH):
        b = min(CH, n - i0)
        tt = t[i0 : i0 + b]
        hh = h[i0 : i0 + b]
        for i in range(b):
            bt = max(bt, tt[i])
            bh = max(bh, hh[i])
            x[i] = 1.0
        for a in range(A + 1):
            s = 0.0
            for i in range(b):
                y[i] = x[i]
                s += x[i]
            P[a, 0] += s
            for c in range(1, B + 1):
                s = 0.0
                for i in range(b):
                    y[i] *= hh[i]
                    s += y[i]
                P[a, c] += s
            if a < A:
                for i in range(b):
                    x[i] *= tt[i]
    return bt, bh


@njit(cache=True)
def _exp_series(P, A, B, C, L, E, p0, q0):
    """Coefficients of prod(1 + x t + y h), scaled by p^a q^b with p, q the sums of t and h."""
    p = P[1, 0] if P[1, 0] > 0.0 else p0
    q = P[0, 1] if P[0, 1] > 0.0 else q0
    for a in range(A + 1):
        for b in range(B + 1):
            L[a, b] = 0.0 if a + b == 0 else (1.0 if (a + b) % 2 else -1.0) * C[a, b] * P[a, b] / p**a / q**b
    E[0, 0] = 1.0
    for a in range(A + 1):
        for b in range(B + 1):
            if a + b == 0:
                continue
            s = 0.0
            if a:
                for i in range(1, a + 1):
                    for j in range(b + 1):
                        s += i * L[i, j] * E[a - i, b - j]
                E[a, b] = s / a
            else:
                for j in range(1, b + 1):
                    s += j * L[0, j] * E[0, b - j]
                E[a, b] = s / b
    return p, q


@njit(cache=True)
def _coefficient(t, h, A, B, umax, C, P, L, eL, E, hid, ht, hh, it, ih):
    """Returns p, q, number of heavy vertices. E: scaled coefficients of all vertices; it, ih: inclusion sums of heavy ones."""
    H = 0
    bt, bh = _powers(t, h, A, B, P)
    while (bt > umax * P[1, 0] or bh > umax * P[0, 1]) and H < len(t):
        ct = umax * P[1, 0]
        ch = umax * P[0, 1]
        new = 0
        for i in range(len(t)):
            if t[i] > ct or h[i] > ch:
                hid[H] = i
                ht[H] = t[i]
                hh[H] = h[i]
                t[i] = 0.0
                h[i] = 0.0
                H += 1
                new += 1
        bt, bh = _powers(t, h, A, B, P)
        if new == 0:
            break
    p, q = _exp_series(P, A, B, C, L, eL, ht[:H].max() if H else 1.0, hh[:H].max() if H else 1.0)
    if H == 0:
        E[:] = eL
        return p, q, 0
    F = np.zeros((H + 1, A + 1, B + 1))
    S = np.zeros((H + 1, A + 1, B + 1))
    F[0] = eL
    S[H, 0, 0] = 1.0
    for k in range(H):
        u = ht[k] / p
        v = hh[k] / q
        for a in range(A + 1):
            for b in range(B + 1):
                F[k + 1, a, b] = (
                    F[k, a, b] + (u * F[k, a - 1, b] if a else 0.0) + (v * F[k, a, b - 1] if b else 0.0)
                )
    for k in range(H - 1, -1, -1):
        u = ht[k] / p
        v = hh[k] / q
        for a in range(A + 1):
            for b in range(B + 1):
                S[k, a, b] = (
                    S[k + 1, a, b] + (u * S[k + 1, a - 1, b] if a else 0.0) + (v * S[k + 1, a, b - 1] if b else 0.0)
                )
    E[:] = F[H]
    for k in range(H):
        s = 0.0
        z = 0.0
        for a in range(A + 1):
            for b in range(B + 1):
                if a < A:
                    s += F[k, a, b] * S[k + 1, A - 1 - a, B - b]
                if b < B:
                    z += F[k, a, b] * S[k + 1, A - a, B - 1 - b]
        it[k] = s
        ih[k] = z
    return p, q, H


@njit(cache=True)
def _log_masses(bt, Tt, bh, Th, idx, A, B, umax, C):
    n = Tt.shape[2]
    kmax = Tt.shape[1] // 2
    t = np.empty(n)
    h = np.empty(n)
    out = np.empty(len(idx))
    P = np.empty((A + 1, B + 1))
    L = np.empty((A + 1, B + 1))
    eL = np.empty((A + 1, B + 1))
    E = np.empty((A + 1, B + 1))
    hid = np.empty(n, np.int64)
    ht = np.empty(n)
    hh = np.empty(n)
    it = np.empty(n)
    ih = np.empty(n)
    for k in range(len(idx)):
        fill(t, bt, Tt, idx[k], kmax)
        fill(h, bh, Th, idx[k], kmax)
        p, q, H = _coefficient(t, h, A, B, umax, C, P, L, eL, E, hid, ht, hh, it, ih)
        out[k] = np.log(E[A, B]) + A * np.log(p) + B * np.log(q)
    return out


@njit(cache=True, fastmath=True)
def _light(tt, hh, p, q, E, A, B, W, ot, oh):
    """t_i times coefficient (A-1, B) and h_i times coefficient (A, B-1) without vertex i, by dividing by 1 + x t_i + y h_i."""
    b = len(tt)
    u = np.empty(CH)
    v = np.empty(CH)
    for i in range(b):
        u[i] = tt[i] * p
        v[i] = hh[i] * q
        W[0, 0, i] = 1.0
    for a in range(A + 1):
        for c in range(B + 1):
            if a + c == 0 or (a == A and c == B):
                continue
            w = W[a, c]
            e = E[a, c]
            if a and c:
                w1 = W[a - 1, c]
                w2 = W[a, c - 1]
                for i in range(b):
                    w[i] = e - u[i] * w1[i] - v[i] * w2[i]
            elif a:
                w1 = W[a - 1, 0]
                for i in range(b):
                    w[i] = e - u[i] * w1[i]
            else:
                w2 = W[0, c - 1]
                for i in range(b):
                    w[i] = e - v[i] * w2[i]
    w1 = W[A - 1, B]
    w2 = W[A, B - 1]
    for i in range(b):
        ot[i] = tt[i] * w1[i]
        oh[i] = hh[i] * w2[i]


@njit(cache=True, fastmath=True)
def _mass_and_gradient(bt, Tt, bh, Th, idx, logw, A, B, zeta, ref, G, umax, C):
    r, w, n = Tt.shape
    kmax = w // 2
    t = np.empty(n)
    h = np.empty(n)
    total = 0.0
    heavy = 0
    P = np.empty((A + 1, B + 1))
    L = np.empty((A + 1, B + 1))
    eL = np.empty((A + 1, B + 1))
    E = np.empty((A + 1, B + 1))
    hid = np.empty(n, np.int64)
    ht = np.empty(n)
    hh = np.empty(n)
    it = np.empty(n)
    ih = np.empty(n)
    W = np.empty((A + 1, B + 1, CH))
    ot = np.empty(CH)
    oh = np.empty(CH)
    for k in range(len(idx)):
        fill(t, bt, Tt, idx[k], kmax)
        fill(h, bh, Th, idx[k], kmax)
        p, q, H = _coefficient(t, h, A, B, umax, C, P, L, eL, E, hid, ht, hh, it, ih)
        heavy += H
        f = np.exp(logw[k] - ref + A * np.log(p) + B * np.log(q))
        total += f * E[A, B]
        for i0 in range(0, n, CH):
            b = min(CH, n - i0)
            _light(t[i0 : i0 + b], h[i0 : i0 + b], 1.0 / p, 1.0 / q, E, A, B, W, ot, oh)
            for side in range(2):
                o = ot if side == 0 else oh
                f1 = f / p if side == 0 else f / q
                at = i0 + side * n
                g0 = G[0, at : at + b]
                if r == 2:
                    a1 = f1 * zeta[k, 0]
                    a2 = f1 * zeta[k, 1]
                    g1 = G[1, at : at + b]
                    g2 = G[2, at : at + b]
                    for i in range(b):
                        g0[i] += f1 * o[i]
                        g1[i] += a1 * o[i]
                        g2[i] += a2 * o[i]
                    continue
                for i in range(b):
                    g0[i] += f1 * o[i]
                for d in range(r):
                    zd = f1 * zeta[k, d]
                    gd = G[d + 1, at : at + b]
                    for i in range(b):
                        gd[i] += zd * o[i]
        for a in range(H):
            for side in range(2):
                v = f * (ht[a] * it[a] / p if side == 0 else hh[a] * ih[a] / q)
                i = hid[a] + side * n
                G[0, i] += v
                for d in range(r):
                    G[d + 1, i] += v * zeta[k, d]
    return total, heavy


class DirectedLayer:
    """Same interface as scale.lattice.Layer for the pair (tail size, head size)."""

    def __init__(self, n, r, key, q, h, tol, tail, even, umax, shift=1.0):
        self.n, self.r, self.key, self.q, self.h, self.tol, self.tail = n, r, key, q, h, tol, tail
        self.even, self.umax, self.shift = even, umax, float(shift)
        A, B = key
        self.m = key
        self.cq = q / sqrt(r * comb(A + B, 2))
        self.logcell = r * log(h / sqrt(2 * pi)) + (log(2) if even else 0.0)
        self.C = np.array(
            [
                [0.0 if a + b == 0 else factorial(a + b - 1) / factorial(a) / factorial(b) for b in range(B + 1)]
                for a in range(A + 1)
            ]
        )

    def _tables(self, theta):
        n = self.n
        a = (self.q, self.cq, self.h, self.kmax, self.shift)
        return (*tables(theta[:n], *a), *tables(theta[n:], *a))

    def select(self, theta):
        n, (A, B) = self.n, self.key
        size = np.linalg.norm(theta[:, 1:], axis=1)
        reach = sqrt(self.cq) * (np.sort(size[:n])[-A:].sum() + np.sort(size[n:])[-B:].sum())
        idx = lattice(self.r, reach + self.tail, self.h, self.even)
        self.kmax = int(np.abs(idx).max())
        bt, Tt, bh, Th = self._tables(theta)
        gauss = -0.5 * self.h**2 * (idx**2).sum(1)
        lb = A * bounds(bt, Tt, idx, 1) + B * bounds(bh, Th, idx, 1) - lgamma(A + 1) - lgamma(B + 1) + gauss
        top = np.argsort(-lb)[: max(32, len(lb) // 50)]
        level = (_log_masses(bt, Tt, bh, Th, idx[top], A, B, self.umax, self.C) + gauss[top]).max()
        near = np.flatnonzero(lb >= level + log(self.tol))
        mass = _log_masses(bt, Tt, bh, Th, idx[near], A, B, self.umax, self.C) + gauss[near]
        top = mass.max()
        self.idx = idx[near[mass >= top + log(self.tol)]]
        self.kmax = int(np.abs(self.idx).max())
        self.zeta = sqrt(self.cq) * self.h * self.idx
        self.logw = -0.5 * self.h**2 * (self.idx**2).sum(1) + self.logcell
        self.ref = float(top) + self.logcell
        return self

    def value(self, theta):
        G = np.zeros((self.r + 1, 2 * self.n))
        bt, Tt, bh, Th = self._tables(theta)
        total, _ = _mass_and_gradient(
            bt, Tt, bh, Th, self.idx, self.logw, *self.key, self.zeta, self.ref, G, self.umax, self.C
        )
        G /= total
        g = np.empty((2 * self.n, self.r + 1))
        g[:, 0] = self.q * G[0]
        for d in range(self.r):
            g[:, d + 1] = G[d + 1] - self.cq * self.shift * theta[:, d + 1] * G[0]
        return log(total) + self.ref, g
