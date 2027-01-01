"""SCALE and the full likelihood on two small networks, both judged by the enumerated likelihood.

    python -m experiments.cscn.small C --starts 1 2 3 [--full]
    python -m experiments.cscn.small D --starts 1 2 3 [--full]

C: the 400 authors with the most distinct teams of two to four, and all teams of two to four among them.
D: the 256 authors with the most citations with at most two authors per side among those present in both roles, and all such
   citations among them.
Ties go to the smaller identifier. No fit enters the selection. With --full the enumerated likelihood is maximized from the same
start with the same penalties, scaled coordinates, bounds and tolerances. One evaluation visits about 10^9 possible hyperedges.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import argparse, csv
from math import comb
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import minimize

from experiments.cscn import graphs
from experiments.cscn.citation_fit import BASIS
from scale import direct, tensor
from scale.tensor import risk_size

SIZE = dict(C=(400, 4), D=(256, 2))


def induced(kind):
    """Selected authors (indices in the registry) and the hyperedges among them with relabeled vertices."""
    graph = graphs.source(kind)
    size, limit = SIZE[kind]
    low = {k: np.asarray(E) for k, E in graph.observed.items() if (max(k) if graph.directed else k) <= limit}
    count = np.zeros((1 + graph.directed) * graph.n, int)
    for E in low.values():
        count += np.bincount(E.ravel(), minlength=len(count))
    count = count.reshape(-1, graph.n)
    score = np.where((count > 0).all(0), count.sum(0), 0)
    ids = np.sort(np.lexsort((np.arange(graph.n), -score))[:size])
    new = np.full(graph.n, -1)
    new[ids] = np.arange(size)
    observed = {}
    for k, E in low.items():
        F = new[E % graph.n]
        F = F[(F >= 0).all(1)].copy()
        if graph.directed:
            F[:, k[0] :] += size
        if len(F):
            observed[k] = np.ascontiguousarray(F, np.int32)
    return graph, ids, observed


@njit(fastmath=True)
def teams(th, beta, g, db):
    """Sum of log(1 + odds) over all teams of two, three and four, its gradient in the vertex parameters and in the intercepts."""
    n = len(th)
    a = th[:, 0].copy()
    x = th[:, 1].copy()
    y = th[:, 2].copy()
    ga = np.zeros(n)
    gx = np.zeros(n)
    gy = np.zeros(n)
    total = 0.0
    c2, c3, c4 = 1 / np.sqrt(2.0), 1 / np.sqrt(6.0), 1 / np.sqrt(12.0)
    for i in range(n):
        for j in range(i + 1, n):
            u = np.exp(beta[0] + a[i] + a[j] + c2 * (x[i] * x[j] + y[i] * y[j]))
            total += np.log1p(u)
            p = u / (1 + u)
            db[0] += p
            ga[i] += p
            ga[j] += p
            gx[i] += p * c2 * x[j]
            gy[i] += p * c2 * y[j]
            gx[j] += p * c2 * x[i]
            gy[j] += p * c2 * y[i]
            aij = a[i] + a[j]
            xij = x[i] + x[j]
            yij = y[i] + y[j]
            dij = x[i] * x[j] + y[i] * y[j]
            P = 0.0
            X = 0.0
            Y = 0.0
            v = 0.0
            for l in range(j + 1, n):
                u = np.exp(beta[1] + aij + a[l] + c3 * (dij + xij * x[l] + yij * y[l]))
                v += np.log1p(u)
                p = u / (1 + u)
                P += p
                X += p * x[l]
                Y += p * y[l]
                ga[l] += p
                gx[l] += p * c3 * xij
                gy[l] += p * c3 * yij
            total += v
            db[1] += P
            ga[i] += P
            ga[j] += P
            gx[i] += c3 * (P * x[j] + X)
            gx[j] += c3 * (P * x[i] + X)
            gy[i] += c3 * (P * y[j] + Y)
            gy[j] += c3 * (P * y[i] + Y)
            for k in range(j + 1, n):
                b = beta[2] + aij + a[k] + c4 * (dij + xij * x[k] + yij * y[k])
                sx = xij + x[k]
                sy = yij + y[k]
                P = 0.0
                X = 0.0
                Y = 0.0
                v = 0.0
                for l in range(k + 1, n):
                    u = np.exp(b + a[l] + c4 * (sx * x[l] + sy * y[l]))
                    p = u / (1 + u)
                    v += np.log1p(u)
                    P += p
                    X += p * x[l]
                    Y += p * y[l]
                    ga[l] += p
                    gx[l] += p * c4 * sx
                    gy[l] += p * c4 * sy
                total += v
                db[2] += P
                ga[i] += P
                ga[j] += P
                ga[k] += P
                gx[i] += c4 * (P * (sx - x[i]) + X)
                gx[j] += c4 * (P * (sx - x[j]) + X)
                gx[k] += c4 * (P * xij + X)
                gy[i] += c4 * (P * (sy - y[i]) + Y)
                gy[j] += c4 * (P * (sy - y[j]) + Y)
                gy[k] += c4 * (P * yij + Y)
    g[:, 0] += ga
    g[:, 1] += gx
    g[:, 2] += gy
    return total


class EnumeratedTeams:
    """Penalized negative log likelihood of the inner-product model for teams of two to four, with free intercepts."""

    def __init__(self, n, observed):
        self.n, self.observed, self.keys = n, observed, sorted(observed)
        assert self.keys == [2, 3, 4]
        self.total = sum(map(len, observed.values()))
        self.calls = 0

    def __call__(self, x):
        th = np.ascontiguousarray(x[: 3 * self.n].reshape(-1, 3))
        beta = x[3 * self.n :]
        g = np.zeros_like(th)
        db = np.zeros(3)
        self.calls += 1
        loss = teams(th, beta, g, db)
        gp = np.zeros_like(th)
        for i, m in enumerate(self.keys):
            E = self.observed[m]
            loss -= beta[i] * len(E) + direct.present(th, E, gp, 1.0)
            db[i] -= len(E)
        return float(loss + 0.5 * (th**2).sum()), np.r_[(g - gp + th).ravel(), db]


@njit(fastmath=True, error_model="numpy")
def losses(o, q, first):
    """Sum of log(1 + o) over the entries of each row j from column first + j on. q receives 1 / (1 + o) there and zero elsewhere.
    For odds up to one, seven terms of log(1 + o) = 2 artanh(z) with z = o / (2 + o) give eight digits."""
    total = 0.0
    for j in range(len(o)):
        q[j, : first + j] = 0.0
        a, b = o[j, first + j :], q[j, first + j :]
        value, big = 0.0, 0
        for l in range(len(a)):
            v = a[l]
            d = 1.0 / ((1.0 + v) * (2.0 + v))
            b[l] = (2.0 + v) * d
            z = v * (1.0 + v) * d
            x = z * z
            big += v > 1.0
            value += z * (1 + x * (1 / 3 + x * (1 / 5 + x * (1 / 7 + x * (1 / 9 + x * (1 / 11 + x / 13))))))
        if big:  # odds above one need the logarithm itself
            value = 0.5 * np.log1p(a).sum()
        total += 2 * value
    return total


@njit(fastmath=True, error_model="numpy")
def citations(U, V, intercepts, gU, gV, db, block=32):
    """Sum of log(1 + odds) over all citations with at most two authors per side, and its gradient in the log coordinates and in the
    intercepts. U and V hold the coordinates by author. The odds of `block` first citing authors with all second ones are a
    matrix product, and so are the derivatives."""
    n, r = U.shape
    V = V.copy()
    store = np.empty((3, block * n))
    total = 0.0
    for a in range(1, 3):
        for i in range(n):
            for i2 in range(i + 1 if a == 2 else i, n if a == 2 else i + 1):
                w = U[i] * U[i2] if a == 2 else U[i].copy()
                keep = V[i].copy(), V[i2].copy()
                V[i] = 0.0  # an author takes one side only
                V[i2] = 0.0
                for b in range(1, 3):
                    c = (a - 1) * 2 + b - 1
                    rows = np.exp(intercepts[c]) * w * (V if b == 2 else np.ones((1, r)))
                    down = np.zeros(r)
                    for j in range(0, len(rows), block):
                        W, T = rows[j : j + block], V[j:]
                        m = len(W), len(T)
                        o = store[0, : m[0] * m[1]].reshape(m)
                        q = store[1, : m[0] * m[1]].reshape(m)
                        np.dot(W, T.T, o)
                        total += losses(o, q, b - 1)
                        s = W * np.dot(q, T)
                        if b == 2:
                            gV[j : j + block] += s
                        for k in range(r):
                            down[k] += s[:, k].sum()
                        gV[j:] += T * np.dot(q.T, W)
                    db[c] += down.sum()
                    gU[i] += down
                    if a == 2:
                        gU[i2] += down
                V[i], V[i2] = keep
    return total


class EnumeratedCitations:
    """Penalized negative log likelihood of the tensor model for at most two authors per side, with free intercepts."""

    def __init__(self, n, observed):
        self.n, self.observed, self.keys = n, observed, sorted(observed)
        assert self.keys == [(1, 1), (1, 2), (2, 1), (2, 2)]
        self.total = sum(map(len, observed.values()))
        self.calls = 0

    def __call__(self, v):
        theta, beta = v[: 6 * self.n].reshape(-1, 3), v[6 * self.n :]
        x = tensor.coordinates(theta, BASIS)
        u, g, db = np.exp(x), np.zeros_like(x), np.zeros(4)
        self.calls += 1
        loss = citations(u[: self.n], u[self.n :], beta, g[: self.n], g[self.n :], db)
        for i, k in enumerate(self.keys):
            E = np.ascontiguousarray(self.observed[k], np.int32)
            p = np.empty((len(E), x.shape[1]))
            loss -= beta[i] * len(E) + tensor.scores(x, E, p).sum()
            tensor.add(g, E, p, np.full(len(E), -1.0))
            db[i] -= len(E)
        return float(loss + 0.5 * (theta**2).sum()), np.r_[(g @ BASIS + theta).ravel(), db]


def lbfgs(objective, x, unit, limit, steps):
    def scaled(v):
        f, g = objective(v / unit)
        return f / objective.total, g / unit / objective.total

    clock = perf_counter()
    r = minimize(
        scaled,
        x * unit,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-limit * unit, limit * unit)),
        options=dict(maxiter=steps, maxfun=10**6, ftol=1e-10, gtol=3e-6, maxls=40),
    )
    return r.x / unit, dict(
        seconds=perf_counter() - clock,
        iterations=int(r.nit),
        evaluations=int(r.nfev),
        converged=bool(r.success),
    )


def full_teams(objective, init, steps):
    n = objective.n
    th = init - init.mean(0)
    size = np.linalg.norm(th[:, 1:], axis=1)
    th[:, 1:] *= np.minimum(1.0, 2 * np.sqrt(np.mean(size**2)) / size)[:, None]  # the start of `direct.fit`
    counts = np.array([len(objective.observed[m]) for m in objective.keys])
    degree = sum(np.bincount(E.ravel(), minlength=n) for E in objective.observed.values())
    mean = degree.mean() + 1
    x = np.r_[th.ravel(), np.log(counts / np.array([comb(n, m) for m in objective.keys]))]
    unit = np.r_[np.repeat(np.sqrt((degree + 1) / mean), 3), np.sqrt(np.maximum(1.0, counts / mean))]
    return lbfgs(objective, x, unit, np.r_[np.full(3 * n, 6.0), np.full(3, 60.0)], steps)


def full_citations(objective, x0, steps):
    n = objective.n
    counts = np.array([len(objective.observed[k]) for k in objective.keys])
    start = tensor.totals(n, tensor.coordinates(x0, BASIS), dict(zip(objective.keys, counts)))
    unit, mean = tensor.units(objective.observed, n, 3)
    return lbfgs(
        objective,
        np.r_[x0.ravel(), [start[k][0] for k in objective.keys]],
        np.r_[unit, np.sqrt(np.maximum(1.0, counts / mean))],
        np.r_[np.full(6 * n, tensor.LIMIT), np.full(4, 60.0)],
        steps,
    )


def scale_fit(kind, observed, n, start, steps):
    """Starting value and SCALE fit. Independent N(0, 1/4) positions, and zero degree parameters or activities."""
    rng = np.random.default_rng(start)
    size = n if kind == "C" else 2 * n
    init = np.c_[np.zeros(size), rng.normal(0, 0.5, (size, 2))]
    if kind == "C":
        th, beta, info = direct.fit(
            observed, n, init, ridge_z=1.0, ridge_a=1.0, steps=steps, later=(40, 80, 150, 400, 1000, 3000)
        )
        return init, np.r_[th.ravel(), [beta[m] for m in sorted(beta)]], info
    theta, beta, info = tensor.fit(observed, n, init, BASIS, steps=steps)
    return init, np.r_[theta.ravel(), [beta[k] for k in sorted(beta)]], info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices="CD")
    p.add_argument("--starts", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--full", action="store_true")
    p.add_argument("--steps", type=int, default=6000)
    a = p.parse_args()
    graph, ids, observed = induced(a.kind)
    n = len(ids)
    objective = (EnumeratedTeams if a.kind == "C" else EnumeratedCitations)(n, observed)
    rows = []
    keep = dict(ids=ids)
    scale_fit(a.kind, observed, n, 0, 25)  # compilation, outside the clock
    if a.kind == "C":
        teams(np.zeros((6, 3)), np.full(3, -3.0), np.zeros((6, 3)), np.zeros(3))
    else:
        citations(np.ones((4, 2)), np.ones((4, 2)), np.full(4, -5.0), np.zeros((4, 2)), np.zeros((4, 2)), np.zeros(4))
    print(
        n,
        "authors",
        {k: len(v) for k, v in observed.items()},
        "possible",
        sum(risk_size(n, k) for k in observed),
        flush=True,
    )
    for start in a.starts:
        init, x, info = scale_fit(a.kind, observed, n, start, a.steps)
        rows.append(
            dict(
                network=a.kind,
                method="SCALE",
                start=start,
                seconds=info["seconds"],
                iterations=info["iterations"],
                converged=info["converged"],
                loss=objective(x)[0],
            )
        )
        keep[f"SCALE_{start}"] = x
        print(rows[-1], flush=True)
        if a.full:
            x, info = (
                full_teams(objective, init, a.steps)
                if a.kind == "C"
                else full_citations(objective, init, a.steps)
            )
            rows.append(
                dict(
                    network=a.kind,
                    method="Full",
                    start=start,
                    seconds=info["seconds"],
                    iterations=info["iterations"],
                    converged=info["converged"],
                    loss=objective(x)[0],
                )
            )
            keep[f"Full_{start}"] = x
            print(rows[-1], flush=True)
        name = graphs.OUT / f"small-{a.kind}{'-full' if a.full else ''}-{'_'.join(map(str, a.starts))}"
        np.savez(str(name) + ".npz", **keep)
        with open(str(name) + ".csv", "w", newline="") as f:
            t = csv.DictWriter(f, rows[0])
            t.writeheader()
            t.writerows(rows)


if __name__ == "__main__":
    main()
