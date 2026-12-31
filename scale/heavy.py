"""Possible hyperedges whose odds are too large for the series, listed by a bounded search."""

import numpy as np
from numba import njit


@njit(cache=True)
def _search(v, m, cut, out, limit):
    """All index sets i_1 < ... < i_m of the decreasing sequence v with sum above cut. Returns their number, at most limit+1."""
    n = len(v)
    idx = np.zeros(m, np.int64)
    part = np.zeros(m + 1)
    N = 0
    d = 0
    idx[0] = 0
    while d >= 0:
        i = idx[d]
        if i > n - (m - d) or part[d] + (m - d) * v[i] <= cut:  # no completion with this or a later vertex
            d -= 1
            if d >= 0:
                idx[d] += 1
            continue
        part[d + 1] = part[d] + v[i]
        if d == m - 1:
            if N < len(out):
                for l in range(m):
                    out[N, l] = idx[l]
            N += 1
            idx[d] += 1
            if N > limit:
                break
        else:
            d += 1
            idx[d] = i + 1
    return N


@njit(cache=True, fastmath=True)
def edge_scores(theta, E, shift, out):
    r = theta.shape[1] - 1
    N, m = E.shape
    c = 1 / np.sqrt(r * m * (m - 1) / 2)
    for e in range(N):
        s = 0.0
        b = 0.0
        for l in range(m):
            s += theta[E[e, l], 0]
        for d in range(1, r + 1):
            t = 0.0
            for l in range(m):
                v = theta[E[e, l], d]
                t += v
                b -= shift * v * v
            b += t * t
        out[e] = s + 0.5 * c * b


@njit(cache=True, fastmath=True)
def edge_gradients(theta, E, w, shift, g):
    """Adds sum_e w_e grad s_e to g."""
    r = theta.shape[1] - 1
    N, m = E.shape
    c = 1 / np.sqrt(r * m * (m - 1) / 2)
    t = np.empty(r + 1)
    for e in range(N):
        for d in range(1, r + 1):
            v = 0.0
            for l in range(m):
                v += theta[E[e, l], d]
            t[d] = v
        for l in range(m):
            i = E[e, l]
            g[i, 0] += w[e]
            for d in range(1, r + 1):
                g[i, d] += w[e] * c * (t[d] - shift * theta[i, d])


def above(theta, m, shift, cut, limit=3_000_000):
    """Index sets with s_e > cut. s_e is at most the sum over members of v_i below (Cauchy-Schwarz)."""
    r = theta.shape[1] - 1
    c = 1 / np.sqrt(r * m * (m - 1) / 2)
    v = theta[:, 0].copy()
    if shift == 1.0:
        v += 0.5 * c * (m - 1) * (theta[:, 1:] ** 2).sum(1)
    order = np.argsort(-v)
    w = v[order]
    if w[:m].sum() <= cut:
        return np.empty((0, m), np.int64)
    out = np.empty((1024, m), np.int64)
    N = _search(w, m, cut, out, limit)
    if N > limit:  # the bound is too loose here: a tighter one per partial set
        out = np.empty((limit, m), np.int64)
        N = _search_tight(order, theta, m, c, shift, cut, out)
        if N > limit:
            raise MemoryError(f"{N} hyperedges of order {m} above the odds limit")
        E = np.sort(out[:N], axis=1)
        s = np.empty(N)
        edge_scores(theta, E, shift, s)
        return E[s > cut]
    if N > len(out):
        out = np.empty((N, m), np.int64)
        _search(w, m, cut, out, limit)
    E = np.sort(order[out[:N]], axis=1)
    s = np.empty(N)
    edge_scores(theta, E, shift, s)
    return E[s > cut]


@njit(cache=True, fastmath=True)
def _search_tight(order, theta, m, c, shift, cut, out):
    """Index sets with s_e above cut. Given a partial set with sum t and k members to come, s_e is at most a constant plus
    the sum over these members of alpha_j + c t'z_j + c (k - shift) |z_j|^2 / 2. Each partial set costs one pass over the vertices.
    """
    n = len(order)
    r = theta.shape[1] - 1
    a = np.empty(n)
    Z = np.empty((r, n))
    Q = np.zeros(n)
    for j in range(n):
        a[j] = theta[order[j], 0]
        for d in range(r):
            Z[d, j] = theta[order[j], d + 1]
            Q[j] += Z[d, j] ** 2
    todo = np.empty((m, n), np.int64)
    size = np.zeros(m, np.int64)
    at = np.zeros(m, np.int64)
    idx = np.zeros(m, np.int64)
    t = np.zeros((m + 1, r))
    head = np.zeros(m + 1)
    u = np.empty(n)
    top = np.empty(m)
    N = 0
    d = 0
    new = True
    while d >= 0:
        if new:  # list the next members that may complete the partial set of size d
            k = m - d
            first = idx[d - 1] + 1 if d else 0
            h = 0.5 * c * (k - shift)
            base = head[d]
            for l in range(r):
                base += 0.5 * c * t[d, l] ** 2
            for j in range(first, n):
                u[j] = a[j] + h * Q[j]
            for l in range(r):
                b = c * t[d, l]
                for j in range(first, n):
                    u[j] += b * Z[l, j]
            rest = 0.0
            if k > 1:  # sum of the k-1 largest
                for l in range(k - 1):
                    top[l] = -1e300
                for j in range(first, n):
                    if u[j] > top[k - 2]:
                        l = k - 2
                        while l > 0 and top[l - 1] < u[j]:
                            top[l] = top[l - 1]
                            l -= 1
                        top[l] = u[j]
                for l in range(k - 1):
                    rest += top[l]
            size[d] = at[d] = 0
            for j in range(first, n - k + 1):
                if base + u[j] + rest > cut:
                    todo[d, size[d]] = j
                    size[d] += 1
            new = False
        if d == m - 1:
            for q in range(size[d]):
                if N < len(out):
                    for l in range(m - 1):
                        out[N, l] = order[idx[l]]
                    out[N, m - 1] = order[todo[d, q]]
                N += 1
            size[d] = 0
        if at[d] >= size[d]:
            d -= 1
            continue
        j = todo[d, at[d]]
        at[d] += 1
        idx[d] = j
        head[d + 1] = head[d] + a[j] - 0.5 * c * shift * Q[j]
        for l in range(r):
            t[d + 1, l] = t[d, l] + Z[l, j]
        d += 1
        new = True
    return N
