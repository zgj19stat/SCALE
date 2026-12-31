"""Full information of every vertex, J_i = sum over orders and possible hyperedges e containing i of p(1-p) x_i x_i'.

x_i = (1, c_m sum_{j in e, j != i} z_j) is the gradient of s_e (inner product). Pairs are enumerated. For higher orders
p(1-p) = sum_q (-1)^{q-1} q u^q in the odds u, and the first two moments of the Gaussian vector give those of the sum of positions.
"""

from math import comb, exp, sqrt
import numpy as np
from numba import njit

from scale.lattice import CH, Layer, fill, polynomial, tables


@njit(cache=True, fastmath=True)
def _moments(base, T, idx, logw, m, features, ref, G, umax):
    """Adds sum_k exp(logw_k - ref) e_m(a_k) incl_i(k) features[k, d] to G[d, i]."""
    n = T.shape[2]
    kmax = T.shape[1] // 2
    D = features.shape[1]
    x = np.empty(n)
    t = np.empty(CH)
    y = np.empty(CH)
    ps = np.empty(m + 1)
    e = np.empty(m + 1)
    eL = np.empty(m + 1)
    hid = np.empty(n, np.int64)
    hx = np.empty(n)
    hinc = np.empty(n)
    for k in range(len(idx)):
        fill(x, base, T, idx[k], kmax)
        p, H = polynomial(x, m, umax, ps, e, eL, hid, hx, hinc)
        f = np.exp(logw[k] - ref + m * np.log(p)) / p
        for i0 in range(0, n, CH):
            b = min(CH, n - i0)
            xx = x[i0 : i0 + b]
            for i in range(b):
                y[i] = xx[i] / p
                t[i] = 1.0
            for j in range(1, m):
                for i in range(b):
                    t[i] = e[j] - y[i] * t[i]
            for i in range(b):
                t[i] *= f * xx[i]
            for d in range(D):
                g = G[d, i0 : i0 + b]
                v = features[k, d]
                for i in range(b):
                    g[i] += v * t[i]
        for a in range(H):
            for d in range(D):
                G[d, hid[a]] += f * hx[a] * hinc[a] * features[k, d]


@njit(cache=True, fastmath=True)
def _pairs(theta, beta, J):
    n, w = theta.shape
    c = 1 / np.sqrt(w - 1)
    a = np.empty(w)
    b = np.empty(w)
    a[0] = b[0] = 1.0
    for i in range(n):
        for j in range(i + 1, n):
            s = beta + theta[i, 0] + theta[j, 0]
            for d in range(1, w):
                s += c * theta[i, d] * theta[j, d]
                a[d] = c * theta[j, d]
                b[d] = c * theta[i, d]
            p = 1 / (1 + np.exp(-s))
            v = p * (1 - p)
            for k in range(w):
                for l in range(w):
                    J[i, k, l] += v * a[k] * a[l]
                    J[j, k, l] += v * b[k] * b[l]


def full_information(theta, beta):
    n, w = theta.shape
    r = w - 1
    J = np.zeros((n, w, w))
    I = np.eye(r)
    z = theta[:, 1:]
    for m, b in beta.items():
        if m == 2:
            _pairs(theta, b, J)
            continue
        c = 1 / sqrt(r * comb(m, 2))
        for q in range(1, 8):
            L = Layer(n, r, m, q, 1.2, 1e-9, 6.0, r >= 3, 0.1).select(theta)
            Z = L.zeta
            F = np.column_stack([np.ones(len(Z)), Z] + [Z[:, a] * Z[:, d] for a in range(r) for d in range(r)])
            G = np.zeros((F.shape[1], n))
            _moments(*tables(theta, q, L.cq, L.h, L.kmax), L.idx, L.logw, m, F, L.ref, G, 0.1)
            G *= (-1) ** (q - 1) * q * exp(L.ref + q * b)
            M0 = G[0]
            S = G[1 : r + 1].T / q
            Q = G[r + 1 :].T.reshape(n, r, r)  # S: c times the member sum
            Q = (Q - q * c * I * M0[:, None, None]) / q**2
            own = c * z
            D = np.zeros((n, w, w))
            D[:, 0, 0] = M0
            first = S - own * M0[:, None]
            D[:, 0, 1:] = D[:, 1:, 0] = first
            D[:, 1:, 1:] = (
                Q
                - np.einsum('ia,ib->iab', own, S)
                - np.einsum('ia,ib->iab', S, own)
                + np.einsum('ia,ib,i->iab', own, own, M0)
            )
            J += D
            if abs(D[:, 0, 0]).max() < 1e-7 * J[:, 0, 0].max():
                break
    return J
