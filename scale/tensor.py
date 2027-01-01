"""SCALE for the tensor model of directed hyperedges with positive coordinates.

A possible hyperedge with tail set T (size a) and head set H (size b) has odds
    exp(beta_ab) sum_k prod_{i in T} u_ik prod_{j in H} v_jk,   k = 1, ..., r,   u, v > 0.
`x` stacks the logarithms of u (rows 0..n-1) and v (rows n..2n-1). With a `basis` B the log coordinates are x = theta B'. The
basis `circle(r)` gives every vertex and role an activity and a position in the plane, theta = (activity, position), and
log u_ik = activity + <direction k, position> for r equally spaced directions. Without a basis theta = x.
The odds are a sum of r products over the members, so Proposition 1 applies with a group embedding that takes r values. The q-th
power of the sum over k is a sum over the compositions j of q into r parts, with the multinomial coefficient as weight and
prod_k u_ik^{j_k} in place of u_ik: no quadrature and no draws are needed. One recursion over the vertices gives the sum for all
pairs of sizes at once. For one tail and one head vertex the second and third powers are products of moment matrices.
    sum_e log(1 + odds_e) = sum_q (-1)^{q-1}/q exp(q beta_ab) W_q,
cut after one term, or after three terms at the pairs of sizes whose second term matters. Pairs of sizes with few possible
hyperedges are listed. The intercepts are profiled out: the expected number of hyperedges equals the observed one.
`fit_uniform` fits the same model to hyperedges drawn with equal probabilities.
"""

from itertools import combinations
from math import comb, exp, factorial, log
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import minimize

from scale.design import sample
from scale.directed import DirectedUniform
from scale.generate import rng_for

EXACT_LIMIT = 250_000  # number of possible hyperedges up to which a pair of sizes is listed
SECOND_TERM = 1e-4  # relative size of the second term above which a pair of sizes uses three terms
BLOCK = 512  # vertices handled at once in the moment matrices
LIMIT = 20.0  # bound of the absolute parameters


def order(key):
    return sum(key) if isinstance(key, tuple) else key


def risk_size(n, key):
    """Number of possible hyperedges."""
    if isinstance(key, tuple):
        return comb(n, key[0]) * comb(n - key[0], key[1])
    return comb(n, key)


def circle(r):
    """Basis of an activity and r equally spaced directions in the plane."""
    angle = 2 * np.pi * np.arange(r) / r
    return np.c_[np.ones(r), np.cos(angle), np.sin(angle)]


def coordinates(theta, basis=None):
    """Log coordinates of the tensor."""
    return np.ascontiguousarray(theta if basis is None else theta @ basis.T)


def compositions(q, r):
    """All vectors of r nonnegative integers with sum q."""
    if r == 1:
        return [(q,)]
    return [(j, *rest) for j in range(q + 1) for rest in compositions(q - j, r - 1)]


@njit(cache=True, fastmath=True)
def scores(x, E, p):
    """log sum_k prod u prod v of every row of E; p receives the shares of the coordinates."""
    m, r = E.shape[1], x.shape[1]
    out = np.empty(len(E))
    for e in range(len(E)):
        top = -np.inf
        for k in range(r):
            s = 0.0
            for i in range(m):
                s += x[E[e, i], k]
            p[e, k] = s
            top = max(top, s)
        s = 0.0
        for k in range(r):
            p[e, k] = np.exp(p[e, k] - top)
            s += p[e, k]
        for k in range(r):
            p[e, k] /= s
        out[e] = top + np.log(s)
    return out


@njit(cache=True, fastmath=True)
def add(g, E, p, w):
    """Adds the gradient of sum_e w_e score_e."""
    for e in range(len(E)):
        for k in range(p.shape[1]):
            v = w[e] * p[e, k]
            for i in range(E.shape[1]):
                g[E[e, i], k] += v


@njit(cache=True, fastmath=True)
def recursion(t, h, A, B, D):
    """D[i, a, b]: coefficient of x^a y^b in the product of 1 + x t_j + y h_j over j >= i."""
    n = len(t)
    D[n] = 0.0
    D[n, 0, 0] = 1.0
    for i in range(n - 1, -1, -1):
        for a in range(A + 1):
            for b in range(B + 1):
                v = D[i + 1, a, b]
                if a:
                    v += t[i] * D[i + 1, a - 1, b]
                if b:
                    v += h[i] * D[i + 1, a, b - 1]
                D[i, a, b] = v


@njit(cache=True, fastmath=True)
def backward(t, h, A, B, D, S, gt, gh):
    """Derivatives in log t and log h of sum S[a, b] D[0, a, b]. Overwrites S."""
    for i in range(len(t)):
        u = v = 0.0
        for a in range(A + 1):
            for b in range(B + 1):
                if a < A:
                    u += S[a + 1, b] * D[i + 1, a, b]
                if b < B:
                    v += S[a, b + 1] * D[i + 1, a, b]
        gt[i] = t[i] * u
        gh[i] = h[i] * v
        for a in range(A + 1):
            for b in range(B + 1):
                s = S[a, b]
                if a < A:
                    s += t[i] * S[a + 1, b]
                if b < B:
                    s += h[i] * S[a, b + 1]
                S[a, b] = s


class Absent:
    """The sum of log(1 + odds) over all possible hyperedges of every pair of sizes, with profiled intercepts."""

    def __init__(self, n, r, counts, fraction=1.0, exact=EXACT_LIMIT):
        self.n, self.r, self.counts, self.fraction = n, r, counts, fraction
        self.keys = sorted(counts)
        self.listed = {k: every(n, k) for k in self.keys if risk_size(n, k) <= exact}
        self.terms = {k: 1 for k in self.keys if k not in self.listed}
        self.beta = {}

    def nodes(self, x, q):
        """Weight, composition, factors scaled to sum one on each side, and the log of the two sums for each composition."""
        n = self.n
        for j in compositions(q, self.r):
            y = x @ np.array(j, float)
            top = np.array([y[:n].max(), y[n:].max()])
            t, h = np.exp(y[:n] - top[0]), np.exp(y[n:] - top[1])
            s = np.array([t.sum(), h.sum()])
            yield factorial(q) / np.prod([factorial(i) for i in j]), j, t / s[0], h / s[1], top + np.log(s)

    def power(self, x, q, keys, keep=True):
        """log W_q for the given pairs of sizes, and the data for the gradient if `keep`."""
        A, B = (max(k[i] for k in keys) for i in (0, 1))
        store, logs = [], []
        for w, j, t, h, s in self.nodes(x, q):
            D = np.empty((self.n + 1, A + 1, B + 1))
            recursion(t, h, A, B, D)
            if keep:
                store.append((j, t, h, D))
            logs.append([log(w) + log(D[(0, *k)]) + k[0] * s[0] + k[1] * s[1] for k in keys])
        logs = np.array(logs)
        top = logs.max(0)
        return top + np.log(np.exp(logs - top).sum(0)), (A, B, store, logs)

    def moments(self, x):
        """log W_2 and log W_3 for one tail and one head vertex, and the data for the gradient."""
        n, r = self.n, self.r
        top = x[:n].max(), x[n:].max()
        u, v = np.exp(x[:n] - top[0]), np.exp(x[n:] - top[1])
        i, j = np.triu_indices(r)
        weight = np.where(i == j, 1.0, 2.0)[:, None]
        second, third = [], []
        for y in (u, v):
            cube = np.zeros((len(i), r))
            for a in range(0, n, BLOCK):
                z = y[a : a + BLOCK]
                cube += (z[:, i] * z[:, j]).T @ z
            second.append(y.T @ y)
            third.append(weight * cube)
        same = (u * v).sum(1)  # a vertex is not both tail and head
        W = (second[0] * second[1]).sum() - (same**2).sum(), (third[0] * third[1] / weight).sum() - (same**3).sum()
        return [log(w) + q * sum(top) for q, w in zip((2, 3), W)], (W, same[:, None], (u, v), second, third, (i, j))

    def add_moments(self, g, data, c):
        """Adds the gradient of c[0] log W_2 + c[1] log W_3 in the log coordinates."""
        W, same, sides, second, third, (i, j) = data
        b, c = 2 * c[0] / W[0], 3 * c[1] / W[1]
        for s, (u, v) in enumerate((sides, sides[::-1])):
            for a in range(0, self.n, BLOCK):
                e = slice(a, a + BLOCK)
                z = u[e]
                d = z @ (b * second[1 - s]) + (z[:, i] * z[:, j]) @ (c * third[1 - s]) - (b * same[e] + c * same[e] ** 2) * v[e]
                g[s * self.n + a : s * self.n + a + len(z)] += z * d

    def logs(self, x, terms, keep=False):
        """log W_q, q = 1, ..., terms[k], for every pair of sizes k, and the data for the gradient."""
        out, data = {k: [] for k in terms}, {}
        for q in (1, 2, 3):
            keys = [k for k in terms if terms[k] >= q and (q == 1 or k != (1, 1))]
            if keys:
                values, data[q] = self.power(x, q, keys, keep)
                data[q] = keys, values, data[q]
                for k, v in zip(keys, values):
                    out[k].append(v)
        if terms.get((1, 1), 1) > 1:
            values, data["moments"] = self.moments(x)
            out[1, 1] += values[: terms[1, 1] - 1]
        return out, data

    def choose(self, x):
        """One or three terms for every pair of sizes, from the relative size of the second term at x."""
        keys = list(self.terms)
        if not keys:
            return {}
        logs, f = self.logs(x, dict.fromkeys(keys, 2))[0], log(self.fraction)
        second = [0.5 * exp(log(self.counts[k]) + logs[k][1] - 2 * logs[k][0] - f) for k in keys]
        self.terms = {k: 3 if s > SECOND_TERM else 1 for k, s in zip(keys, second)}
        return dict(zip(keys, second))

    def intercept(self, logs, count):
        """beta with sum_q (-1)^{q-1} exp(q beta) W_q = count. The left side increases in beta, since W_2^2 <= W_1 W_3."""
        beta = log(count) - logs[0]
        for _ in range(200):
            t = [(-1) ** q * exp(min((q + 1) * beta + v, 600.0)) for q, v in enumerate(logs)]
            step = (sum(t) - count) / sum((q + 1) * v for q, v in enumerate(t))
            beta -= max(-1.0, min(1.0, step))
            if abs(step) < 1e-13:
                break
        return beta, t

    def __call__(self, x, g=None):
        """Total over the pairs of sizes of fraction * sum log(1 + odds), and its gradient at fixed intercepts."""
        total, f = 0.0, self.fraction
        logs, data = self.logs(x, self.terms, g is not None)
        parts = {}
        for k in self.terms:
            self.beta[k], parts[k] = self.intercept([v + log(f) for v in logs[k]], self.counts[k])
            total += sum(v / (q + 1) for q, v in enumerate(parts[k]))
        if g is not None:
            gt, gh = np.empty(self.n), np.empty(self.n)
            if "moments" in data:
                self.add_moments(g, data.pop("moments"), [parts[1, 1][q - 1] / q for q in (2, 3)])
            for q, (keys, logw, (A, B, store, rows)) in data.items():
                for (j, t, h, D), row in zip(store, rows):
                    S = np.zeros((A + 1, B + 1))
                    for i, k in enumerate(keys):
                        S[k] = parts[k][q - 1] / q * exp(row[i] - logw[i]) / D[(0, *k)]
                    backward(t, h, A, B, D, S, gt, gh)
                    for c, v in enumerate(j):
                        if v:
                            g[: self.n, c] += v * gt
                            g[self.n :, c] += v * gh
        for k, E in self.listed.items():
            p = np.empty((len(E), self.r))
            s = scores(x, E, p)
            self.beta[k] = beta = profile(s, self.counts[k] / f)
            total += f * np.logaddexp(0, beta + s).sum()
            if g is not None:
                add(g, E, p, f / (1 + np.exp(-beta - s)))
        return total


def totals(n, x, counts, beta=None):
    """Intercept and sum of log(1 + odds) over all possible hyperedges, by pair of sizes, from three terms or the list.

    Without `beta` the intercepts give the expected numbers of hyperedges in `counts`.
    """
    o = Absent(n, x.shape[1], counts)
    out = {}
    for k, logs in o.logs(x, dict.fromkeys(o.terms, 3))[0].items():
        b = o.intercept(logs, counts[k])[0] if beta is None else beta[k]
        out[k] = b, sum((-1) ** q / (q + 1) * exp((q + 1) * b + v) for q, v in enumerate(logs))
    for k, E in o.listed.items():
        s = scores(x, E, np.empty((len(E), x.shape[1])))
        b = profile(s, counts[k]) if beta is None else beta[k]
        out[k] = b, float(np.logaddexp(0, b + s).sum())
    return out


def profile(s, count):
    """Intercept with expected number of hyperedges `count` for the scores s of all possible hyperedges."""
    beta = log(count) - np.logaddexp.reduce(s)
    for _ in range(200):
        v = 1 / (1 + np.exp(-beta - s))
        step = (v.sum() - count) / (v * (1 - v)).sum()
        beta -= max(-1.0, min(1.0, step))
        if abs(step) < 1e-12:
            break
    return float(beta)


def every(n, key):
    """All possible hyperedges of a pair of sizes."""
    a, b = key
    return np.array(
        [
            t + tuple(n + j for j in h)
            for t in combinations(range(n), a)
            for h in combinations([i for i in range(n) if i not in t], b)
        ],
        np.int32,
    )


def units(observed, n, r):
    """Scale of the coordinates in the optimizer: square root of the number of hyperedges of a vertex in a role."""
    degree = sum(np.bincount(E.ravel(), minlength=2 * n) for E in observed.values())
    return np.repeat(np.sqrt((degree + 1) / (degree.mean() + 1)), r), degree.mean() + 1


def fit(observed, n, x0, basis=None, ridge=1.0, fraction=1.0, steps=6000, first=60, verbose=False, exact=EXACT_LIMIT):
    """Minimizes the negative log likelihood plus ridge / 2 times the sum of squares of theta.

    observed  pair of sizes -> array of present hyperedges, heads numbered from n on
    x0        starting value of theta
    fraction  share of the possible hyperedges that belongs to the training data
    Returns theta, the intercepts by pair of sizes, and a record of the fit.
    """
    clock = perf_counter()
    d = x0.shape[1]
    r = d if basis is None else len(basis)
    observed = {k: np.ascontiguousarray(observed[k], np.int32) for k in sorted(observed) if len(observed[k])}
    absent = Absent(n, r, {k: len(E) for k, E in observed.items()}, fraction, exact)
    total = sum(absent.counts.values())
    share = {k: np.empty((len(E), r)) for k, E in observed.items()}
    unit, _ = units(observed, n, d)

    def objective(v):
        theta = (v / unit).reshape(-1, d)
        x = coordinates(theta, basis)
        g = np.zeros_like(x)
        value = absent(x, g)
        for k, E in observed.items():
            value -= absent.beta[k] * len(E) + scores(x, E, share[k]).sum()
            add(g, E, share[k], np.full(len(E), -1.0))
        value += 0.5 * ridge * float((theta**2).sum())
        return value / total, ((g if basis is None else g @ basis) + ridge * theta).ravel() / unit / total

    x = np.clip(x0, -LIMIT, LIMIT).ravel() * unit
    iterations = evaluations = 0
    converged = False
    while iterations < steps:
        res = minimize(
            objective,
            x,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-LIMIT * u, LIMIT * u) for u in unit],
            options=dict(
                maxiter=min(first if not iterations else steps, steps - iterations),
                maxfun=10**6, ftol=1e-10, gtol=3e-6, maxls=40,
            ),
        )
        x, before = res.x, dict(absent.terms)
        iterations += int(res.nit)
        evaluations += int(res.nfev)
        second = absent.choose(coordinates((x / unit).reshape(-1, d), basis))
        if verbose:
            print(iterations, evaluations, f"{res.fun * total:.3f}", res.message, round(perf_counter() - clock, 1), flush=True)
        if res.success and absent.terms == before:
            converged = True
            break
    value, _ = objective(x)
    x = np.ascontiguousarray((x / unit).reshape(-1, d))
    return x, dict(absent.beta), dict(
        seconds=perf_counter() - clock,
        iterations=iterations,
        evaluations=evaluations,
        converged=converged,
        objective=float(value * total),
        bounds_hit=int((np.abs(x) > LIMIT - 1e-9).sum()),
        terms={str(k): v for k, v in absent.terms.items()},
        second={str(k): v for k, v in second.items()},
    )


def fit_uniform(observed, n, x0, seed, gamma, basis=None, ridge=1.0, mask=None, fraction=1.0, steps=6000):
    """The same model and penalty with gamma equally likely draws per present hyperedge and offsets.

    Draws that fall in the held-out region `mask` are discarded.
    """
    clock = perf_counter()
    c = x0.shape[1]
    r = c if basis is None else len(basis)
    keys = [k for k in sorted(observed) if len(observed[k])]
    total = sum(len(observed[k]) for k in keys)
    data = {}
    for k in keys:
        E, y, o, _, _ = sample(
            DirectedUniform(n, *k), observed[k], gamma * len(observed[k]) / fraction, rng_for(seed, 23, *k)
        )
        keep = y | ~mask.test(k, E.astype(np.int32)) if mask is not None else np.ones(len(E), bool)
        E = np.ascontiguousarray(E[keep], np.int32)
        data[k] = E, y[keep], o[keep], np.empty((len(E), r))
    drawn = perf_counter() - clock
    unit, mean = units({k: observed[k] for k in keys}, n, c)
    counts = np.array([len(observed[k]) for k in keys])
    unit = np.r_[unit, np.sqrt(np.maximum(1.0, counts / mean))]
    d = x0.size
    limit = np.r_[np.full(d, LIMIT), np.full(len(keys), 200.0)]

    def objective(v):
        theta = (v[:d] / unit[:d]).reshape(-1, c)
        x = coordinates(theta, basis)
        beta = v[d:] / unit[d:]
        g, gb, value = np.zeros_like(x), np.empty(len(keys)), 0.0
        for i, k in enumerate(keys):
            E, y, o, p = data[k]
            eta = beta[i] + scores(x, E, p) + o
            value += np.logaddexp(0, np.where(y, -eta, eta)).sum()
            w = 1 / (1 + np.exp(-eta)) - y
            add(g, E, p, w)
            gb[i] = w.sum()
        value += 0.5 * ridge * float((theta**2).sum())
        return value / total, np.r_[((g if basis is None else g @ basis) + ridge * theta).ravel(), gb] / unit / total

    beta = np.array([log(counts[i] / fraction) - Absent(n, r, {k: counts[i]}, exact=0).power(coordinates(x0, basis), 1, [k])[0][0] for i, k in enumerate(keys)])
    res = minimize(
        objective,
        np.clip(np.r_[x0.ravel(), beta], -limit, limit) * unit,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-limit * unit, limit * unit)),
        options=dict(maxiter=steps, maxfun=10**6, ftol=1e-10, gtol=3e-6, maxls=40),
    )
    x = np.ascontiguousarray((res.x[:d] / unit[:d]).reshape(-1, c))
    return x, dict(zip(keys, res.x[d:] / unit[d:])), dict(
        seconds=perf_counter() - clock,
        preparation=drawn,
        iterations=int(res.nit),
        evaluations=int(res.nfev),
        converged=bool(res.success),
        objective=float(res.fun * total),
        bounds_hit=int((np.abs(x) > LIMIT - 1e-9).sum()),
        retained=int(sum(len(v[0]) for v in data.values())),
    )
