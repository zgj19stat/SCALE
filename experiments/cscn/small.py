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
from scipy.special import expit

from experiments.cscn import graphs
from scale import difference_tensor as T
from scale import direct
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


@njit(fastmath=True)
def citations(w, n, s, grad, ds):
    """-sum log(1-p) over all possible hyperedges with at most two authors per side; p = s sigmoid(f)."""
    U = w[:n]
    V = w[n:]
    tot = 0.0
    for a in range(1, 3):
        for b in range(1, 3):
            q = (a - 1) * 2 + b - 1
            c = 1 / np.sqrt(a + b)
            S = s[q]
            for i in range(n):
                for i2 in range(i + 1 if a == 2 else i, n if a == 2 else i + 1):
                    x0 = c * (U[i, 0] * (U[i2, 0] if a == 2 else 1.0))
                    x1 = c * (U[i, 1] * (U[i2, 1] if a == 2 else 1.0))
                    g0 = 0.0
                    g1 = 0.0
                    v = 0.0
                    dd = 0.0
                    for j in range(n):
                        if j == i or j == i2:
                            continue
                        if b == 1:
                            f = x0 * V[j, 0] + x1 * V[j, 1]
                            p = 1 / (1 + np.exp(-f))
                            u = S * p
                            v -= np.log1p(-u)
                            e = 1 / (1 - u)
                            dd += p * e
                            h = e * u * (1 - p)
                            g0 += h * V[j, 0]
                            g1 += h * V[j, 1]
                            grad[n + j, 0] += h * x0
                            grad[n + j, 1] += h * x1
                        else:
                            y0 = x0 * V[j, 0]
                            y1 = x1 * V[j, 1]
                            t0 = 0.0
                            t1 = 0.0
                            for l in range(j + 1, n):
                                if l == i or l == i2:
                                    continue
                                f = y0 * V[l, 0] + y1 * V[l, 1]
                                p = 1 / (1 + np.exp(-f))
                                u = S * p
                                v += u + 0.5 * u * u + u * u * u / 3
                                e = 1 + u
                                dd += p * e
                                h = e * u * (1 - p)
                                t0 += h * V[l, 0]
                                t1 += h * V[l, 1]
                                grad[n + l, 0] += h * y0
                                grad[n + l, 1] += h * y1
                            g0 += t0 * V[j, 0]
                            g1 += t1 * V[j, 1]
                            grad[n + j, 0] += t0 * x0
                            grad[n + j, 1] += t1 * x1
                    tot += v
                    ds[q] += dd
                    if a == 2:
                        grad[i, 0] += c * g0 * U[i2, 0]
                        grad[i, 1] += c * g1 * U[i2, 1]
                        grad[i2, 0] += c * g0 * U[i, 0]
                        grad[i2, 1] += c * g1 * U[i, 1]
                    else:
                        grad[i, 0] += c * g0
                        grad[i, 1] += c * g1
    return tot


class EnumeratedCitations:
    """The penalized objective of `difference_tensor`, with the sum over all possible hyperedges enumerated."""

    def __init__(self, n, observed):
        self.n, self.keys = n, sorted(observed)
        assert self.keys == [(1, 1), (1, 2), (2, 1), (2, 2)]
        self.base = T.DifferenceObjective(n, 2, observed, {k: None for k in self.keys}, 1.0, 1.0, T.Mellin())
        self.total = sum(map(len, observed.values()))
        self.calls = 0

    def __call__(self, x):
        o = self.base
        w, beta, d = o.unpack(x)
        w = np.ascontiguousarray(w)
        b = o.xmat @ beta + d - o.log_n
        s = expit(b)
        grad = np.zeros_like(w)
        ds = np.zeros(4)
        self.calls += 1
        loss = citations(w, self.n, s, grad, ds)
        gb = ds * s * (1 - s)
        square = np.zeros(3)
        for i, k in enumerate(self.keys):
            v, e = T._layer(w, s[i], o.E[k], np.empty(0), *o.table(), True, grad, square)
            loss += v
            gb[i] += e * s[i] * (1 - s[i])
        loss += 0.5 * (w**2).sum() + 0.5 * (d @ d + beta[1:] @ beta[1:])
        grad += w
        trend = o.xmat.T @ gb
        trend[1:] += beta[1:]
        return float(loss), np.r_[grad.ravel(), trend, gb + d]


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


def full_citations(objective, observed, w0, steps):
    o = objective.base
    n = objective.n
    degree = sum(np.bincount(E.ravel(), minlength=2 * n) for E in observed.values())
    mean = degree.mean() + 1
    counts = np.array([len(observed[k]) for k in o.keys])
    d = np.log(2 * counts)
    beta = np.zeros(o.xmat.shape[1])
    beta[0] = d.mean()
    x = np.r_[w0.ravel(), beta, d - beta[0]]
    unit = np.r_[
        np.repeat(np.sqrt((degree + 1) / mean), 2),
        np.sqrt(np.maximum(1.0, np.r_[np.square(o.xmat).T @ counts, counts] / mean)),
    ]
    return lbfgs(objective, x, unit, np.r_[np.full(o.dim, 6.0), np.full(len(x) - o.dim, 120.0)], steps)


def scale_fit(kind, observed, n, start, steps):
    """Starting value and SCALE fit. Teams: independent N(0, 1/4) positions and zero degree parameters. Citations: |N(0.3, 0.2^2)|."""
    rng = np.random.default_rng(start)
    if kind == "C":
        init = np.c_[np.zeros(n), rng.normal(0, 0.5, (n, 2))]
        th, beta, info = direct.fit(
            observed, n, init, ridge_z=1.0, ridge_a=1.0, steps=steps, later=(40, 80, 150, 400, 1000, 3000)
        )
        return init, np.r_[th.ravel(), [beta[m] for m in sorted(beta)]], info
    w0 = np.abs(rng.normal(0.3, 0.2, (2 * n, 2)))
    est, info, obj = T.fit_tensor(observed, n, w0, start, 4.0, steps=steps)
    info["iterations"] = sum(t["iterations"] for t in info["trace"])
    return w0, obj.pack(est), info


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
        citations(np.zeros((8, 2)), 4, np.full(4, 0.01), np.zeros((8, 2)), np.zeros(4))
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
                else full_citations(objective, observed, init, a.steps)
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
