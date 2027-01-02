"""SCALE: maximum likelihood from every possible hyperedge for models whose odds have the product form of Proposition 1.

Order m has odds exp(beta_m + s_e). The sum of log(1 + odds) over all possible hyperedges is evaluated in one of two ways.
  Exact   all possible hyperedges are listed (small orders only).
  Series  sum_e log(1 + exp(beta + s_e)) = sum_{q>=1} (-1)^{q-1}/q exp(q beta) Z_q with Z_q = sum_e exp(q s_e), cut after
          one or three terms. Each Z_q is a sum over the nodes of a lattice of coefficients of polynomials
          (scale/lattice.py, scale/lattice_directed.py). With three terms, possible hyperedges with odds above HEAVY are
          listed (scale/heavy.py) and enter exactly.
The intercepts are profiled out: at every parameter value the expected number of hyperedges equals the observed one.
Nesting effects (`nested`) multiply the odds of listed possible hyperedges by exp(delta_m). The sum changes only at these sets.
Models: inner product, squared distance (`distance`), and the directed inner product (orders are pairs of sizes).
"""

from math import comb, exp, log
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import minimize

from scale.domain import candidate_chunks
from scale.heavy import above, edge_gradients, edge_scores
from scale.lattice import Layer, present
from scale.lattice_directed import DirectedLayer
from scale.nested import member

EXACT_LIMIT = 250_000  # number of possible hyperedges up to which an order is listed
SECOND_TERM = 1e-4  # relative size of the second term above which an order uses three terms
HEAVY = 0.2  # odds above which a possible hyperedge leaves the three-term series


@njit(cache=True, fastmath=True)
def _count(s, beta):
    f = 0.0
    d = 0.0
    for e in range(len(s)):
        p = 1.0 / (1.0 + np.exp(-beta - s[e]))
        f += p
        d += p * (1.0 - p)
    return f, d


@njit(cache=True, fastmath=True)
def _logistic(s, beta, p):
    total = 0.0
    for e in range(len(s)):
        u = np.exp(beta + s[e])
        p[e] = u / (1.0 + u)
        total += np.log1p(u)
    return total


@njit(cache=True, fastmath=True)
def _beyond(s, beta, w):
    """log(1 + u) minus its three-term series over the listed odds u; w receives its derivative u/(1+u) - u + u^2 - u^3."""
    total = 0.0
    f = 0.0
    d = 0.0
    for e in range(len(s)):
        u = np.exp(beta + s[e])
        p = u / (1.0 + u)
        w[e] = u * u * u * (-u / (1.0 + u))
        total += np.log1p(u) - u + 0.5 * u * u - u * u * u / 3.0
        f += w[e]
        d += p * (1.0 - p) - u + 2.0 * u * u - 3.0 * u * u * u
    return total, f, d


@njit(cache=True, fastmath=True)
def _lifted(s, beta, delta, w, p):
    """Sum of log(1 + u e^delta) - log(1 + u) over the listed odds u. w receives its derivative in beta and p the
    probabilities with the effect. Also the sums of w and of its derivative."""
    total = 0.0
    f = 0.0
    d = 0.0
    up = np.exp(delta)
    for e in range(len(s)):
        u = np.exp(beta + s[e])
        v = u * up
        q = u / (1.0 + u)
        p[e] = v / (1.0 + v)
        w[e] = p[e] - q
        total += np.log1p(v) - np.log1p(u)
        f += w[e]
        d += p[e] * (1.0 - p[e]) - q * (1.0 - q)
    return total, f, d


class Exact:
    """All possible hyperedges of one order."""

    def __init__(self, n, r, m, count, shift, nested=None):
        self.E = np.concatenate(list(candidate_chunks(n, m))).astype(np.int32)
        self.shift = shift
        self.s = np.empty(len(self.E))
        self.p = np.empty(len(self.E))
        self.count = count
        self.beta = log(count / len(self.E))
        self.nested = None if nested is None else member(self.E, nested)
        self.delta = 0.0

    def select(self, theta, first_only=False):
        pass

    def size(self):
        return ["exact"]

    def absent(self, theta, first_only=False):
        edge_scores(theta, self.E, self.shift, self.s)
        if self.nested is not None:
            self.s[self.nested] += self.delta
        beta = self.beta
        for _ in range(100):
            f, d = _count(self.s, beta)
            step = max(-2.0, min(2.0, (f - self.count) / max(d, 1e-300)))
            beta -= step
            if abs(step) < 1e-10:
                break
        else:
            raise ArithmeticError("The intercept did not converge")
        self.beta = beta
        g = np.zeros_like(theta)
        total = _logistic(self.s, beta, self.p)
        edge_gradients(theta, self.E, self.p, self.shift, g)
        return beta, total, g

    def expected(self):
        """Expected number of present hyperedges among the nested sets."""
        return float(self.p[self.nested].sum())


class Series:
    """The series of one order with one or three terms, corrected at the listed hyperedges when it has three."""

    def __init__(self, n, r, m, count, h, tol, tail, umax, shift, fraction=1.0, nested=None):
        kind = DirectedLayer if isinstance(m, tuple) else Layer
        # Higher powers weigh large odds more and get a finer step.
        self.new = lambda q: kind(
            n, r, m, q, h if q == 1 or r >= 3 else min(h, 1.2), tol, tail, r >= 3, umax, shift
        )
        self.adapt = r >= 3
        self.tol = tol
        self.layers = [self.new(q) for q in (1, 2, 3)]
        self.shift = shift
        self.m = m
        self.count, self.terms, self.lf, self.fraction = count, 1, log(fraction), fraction
        self.heavy = None
        # The nested sets with their scores, derivatives and probabilities.
        self.nested = None if nested is None else (nested, *np.empty((3, len(nested))))
        self.delta = 0.0

    def select(self, theta, first_only=False):
        for L in self.layers[: 1 if first_only else self.terms]:
            L.select(theta)
        if not first_only and self.terms == 3:
            self.list_heavy(theta)

    def list_heavy(self, theta):
        self.heavy = None
        if isinstance(self.m, tuple) or self.fraction < 1.0:
            return
        logZ = [L.value(theta)[0] for L in self.layers]
        if self.nested is not None:
            edge_scores(theta, self.nested[0], self.shift, self.nested[1])
        # The list depends on the intercept, and the intercept on the list: start low and repeat until both settle.
        beta = log(self.count) - logZ[0]
        for _ in range(12):
            E = above(theta, self.m, self.shift, log(HEAVY) - beta)
            heavy = None
            if len(E):
                heavy = E, np.empty(len(E)), np.empty(len(E))
                edge_scores(theta, E, self.shift, heavy[1])
            old = beta
            try:
                beta, _ = self.intercept(logZ, heavy)
            except FloatingPointError:
                break
            if abs(beta - old) < 0.02:
                break
        self.heavy = heavy

    def choose_terms(self, theta):
        """Relative size of the second term at theta decides between one and three terms."""
        for L in self.layers[:2]:
            L.select(theta)
        z1, z2 = (L.value(theta)[0] + self.lf for L in self.layers[:2])
        self.second = 0.5 * exp(log(self.count) + z2 - 2 * z1)
        self.terms = 3 if self.second > SECOND_TERM else 1
        if self.adapt:  # small terms need less relative accuracy, and nodes are many from rank three on
            for L in self.layers[1:]:
                L.tol = max(self.tol, min(100 * self.tol, 0.1 * self.tol / self.second))
        self.select(theta)

    def size(self):
        out = [len(L.idx) for L in self.layers[: self.terms]]
        return out + ([f"+{len(self.heavy[0])}"] if self.heavy is not None and self.terms == 3 else [])

    def intercept(self, logZ, heavy):
        """beta with expected number of hyperedges equal to the count, and the terms (-1)^{q-1} x^q Z_q."""
        lc = log(self.count)
        Q = len(logZ)
        lR = [logZ[q] - (q + 1) * logZ[0] + q * lc for q in range(Q)]  # x^q Z_q = R_q u^q count, u = x Z_1 / count
        base = lc - logZ[0]
        lu = 0.0
        for _ in range(200):
            t = [(-1) ** q * exp(min(lR[q] + (q + 1) * lu, 600.0)) for q in range(Q)]
            f = sum(t) - 1.0
            d = sum((q + 1) * t[q] for q in range(Q))
            if heavy is not None:
                _, a, b = _beyond(heavy[1], base + lu, heavy[2])
                f += a / self.count
                d += b / self.count
            if self.nested is not None:
                _, a, b = _lifted(self.nested[1], base + lu, self.delta, *self.nested[2:])
                f += self.fraction * a / self.count
                d += self.fraction * b / self.count
            if not d > 0:
                raise FloatingPointError("series outside its range")
            step = max(-1.0, min(1.0, f / d))
            lu -= step
            if abs(step) < 1e-13:
                break
        else:
            if not abs(step) < 1e-10:  # otherwise the steps have reached the rounding error of the listed odds
                raise FloatingPointError("The intercept did not converge")
        return base + lu, [v * self.count for v in t]

    def absent(self, theta, first_only=False):
        vals = [L.value(theta) for L in self.layers[: 1 if first_only else self.terms]]
        heavy = self.heavy if len(vals) == 3 else None
        if heavy is not None:
            edge_scores(theta, heavy[0], self.shift, heavy[1])
        if self.nested is not None:
            edge_scores(theta, self.nested[0], self.shift, self.nested[1])
        beta, terms = self.intercept([v + self.lf for v, _ in vals], heavy)
        g = np.zeros_like(theta)
        total = 0.0
        for q, ((_, gq), t) in enumerate(zip(vals, terms), 1):
            total += t / q
            g += (t / q) * gq
        if heavy is not None:
            total += _beyond(heavy[1], beta, heavy[2])[0]
            edge_gradients(theta, heavy[0], heavy[2], self.shift, g)
        if self.nested is not None:
            E, s, w, p = self.nested
            total += self.fraction * _lifted(s, beta, self.delta, w, p)[0]
            edge_gradients(theta, E, self.fraction * w, self.shift, g)
        return beta, total, g

    def expected(self):
        """Expected number of present hyperedges among the nested sets."""
        return self.fraction * float(self.nested[3].sum())

    def next_term(self, theta, beta):
        """Relative size of the first neglected term at the solution, without the listed hyperedges."""
        q = self.terms + 1
        z = q * beta + self.new(q).select(theta).value(theta)[0] + self.lf
        out = exp(z)
        if self.heavy is not None and self.terms == 3:
            out -= float(np.exp(q * (beta + self.heavy[1])).sum())
        return out / (q * self.count)


def sizes(n, m):
    return comb(n, m[0]) * comb(n - m[0], m[1]) if isinstance(m, tuple) else comb(n, m)


def fit(
    observed,
    n,
    init,
    *,
    sampled=None,
    nested=None,
    loss=None,
    beta0=None,
    h=1.5,
    tol=1e-6,
    tail=4.5,
    umax=0.1,
    cap=2.0,
    ridge_z=0.0,
    ridge_a=0.0,
    fraction=1.0,
    steps=520,
    early=(10, 20),
    later=(40, 80, 150, 220),
    ftol=1e-10,
    gtol=3e-6,
    exact_limit=EXACT_LIMIT,
    terms=None,
    distance=False,
    bound=6.0,
    precondition=True,
    certify=False,
    verbose=False,
):
    """Maximize the likelihood over theta = (alpha, z) and the intercepts. Returns theta, the intercepts and the details.

    observed  order -> (N, m) array of present hyperedges
    init      starting value, for example scale.likelihood.spectral
    sampled   order -> (hyperedges, present, offset) of further orders that enter with offsets, with kernel `loss` and
              starting intercepts `beta0` (scale/pairs.py)
    nested    order -> possible hyperedges whose log odds increase by delta_m, for example scale.nested.inside(observed)
    h, tol, tail     step of the lattice, relative size below which a node is dropped, and reach of the first selection
    ridge_z, ridge_a penalties (ridge / 2) times the sums of squared positions and degree parameters
    fraction         share of the possible hyperedges that belong to the data when some are held out at random
    steps            limit of the total number of iterations
    early     iterations of the first runs, which use one term and choose the nodes at every evaluation
    later     iterations of the following runs, which choose the numbers of terms and the nodes at their start
    terms     fixed number of terms (chosen by the size of the second term if None)
    bound     limit of the absolute value of every coordinate of theta
    certify   report the first neglected term of the series at the solution
    """
    started = perf_counter()
    r = init.shape[1] - 1
    sampled, nested = sampled or {}, nested or {}
    directed = len(init) == 2 * n
    shift = lambda m: float(m) if distance else 1.0

    def centered(t):
        return np.concatenate((t[:n] - t[:n].mean(0), t[n:] - t[n:].mean(0))) if directed else t - t.mean(0)

    orders = sorted(observed)
    obs = {m: np.ascontiguousarray(observed[m]) for m in orders}
    extra = sorted(sampled)
    K = len(extra)
    norm = sum(len(obs[m]) for m in orders) + sum(int(sampled[m][1].sum()) for m in extra)
    terms_ = {
        m: (
            Exact(n, r, m, len(obs[m]), shift(m), nested.get(m))
            if not directed and sizes(n, m) <= exact_limit
            else Series(n, r, m, len(obs[m]), h, tol, tail, umax, shift(m), fraction, nested.get(m))
        )
        for m in orders
    }
    theta = centered(init)
    size = np.linalg.norm(theta[:, 1:], axis=1)
    theta[:, 1:] *= np.minimum(1.0, cap * np.sqrt(np.mean(size**2)) / np.maximum(size, 1e-300))[:, None]
    b = np.array([beta0[m] for m in extra]) if K else np.empty(0)
    lift = sorted(nested)
    J = len(lift)
    within = np.array([member(obs[m], nested[m]).sum() for m in lift], float)  # present nested hyperedges
    d0 = [log(k / len(nested[m]) * sizes(n, m) / len(obs[m])) for m, k in zip(lift, within)]
    dim = theta.size
    betas = {}
    one = True
    moving = True
    failures = [0]

    # Coordinates of a vertex are scaled by the square root of its degree, which is proportional to its information.
    degree = sum(np.bincount(np.asarray(E).ravel(), minlength=len(init)) for E in obs.values())
    for m in extra:
        degree = degree + np.bincount(sampled[m][0][np.asarray(sampled[m][1], bool)].ravel(), minlength=len(init))
    unit = np.sqrt((degree + 1.0) / (degree.mean() + 1.0)) if precondition else np.ones(len(init))
    unit = np.repeat(unit, r + 1)
    unit_b = np.array(
        [max(1.0, (sampled[m][1].sum() / (degree.mean() + 1.0)) ** 0.5) if precondition else 1.0 for m in extra]
    )
    unit_d = np.maximum(1.0, np.sqrt(within / 3))

    best = [None]

    def objective(x):
        """The likelihood. A distant trial point without a finite value gets a steep bowl around the best point of this
        run."""
        try:
            value, slope = evaluate(x)
            if np.isfinite(value) and np.isfinite(slope).all():
                if best[0] is None or value < best[0][1]:
                    best[0] = x.copy(), value, float(np.linalg.norm(slope))
                return value, slope
        except (ArithmeticError, ValueError):
            pass
        if best[0] is None:
            raise ArithmeticError("The starting value has no finite likelihood")
        x0, value, slope = best[0]
        step = x - x0
        steep = 10 * (slope + 1e-8) / max(float(np.linalg.norm(step)), 1e-300)
        failures[0] += 1
        return value + steep * float(step @ step), 2 * steep * step

    def evaluate(x):
        th = centered((x[:dim] / unit).reshape(-1, r + 1))
        g = np.zeros_like(th)
        gp = np.zeros_like(th)
        gb = np.zeros(K)
        gd = np.zeros(J)
        value = 0.0
        for j, m in enumerate(lift):
            terms_[m].delta = x[dim + K + j] / unit_d[j]
        for m, T in terms_.items():
            if moving:
                T.select(th, True)
            betas[m], a, ga = T.absent(th, one)
            value += a - len(obs[m]) * betas[m] - present(th, obs[m], gp, shift(m))
            g += ga
        g -= gp
        for j, m in enumerate(lift):
            gd[j] = terms_[m].expected() - within[j]
            value -= within[j] * terms_[m].delta
        for j, m in enumerate(extra):
            E, y, o = sampled[m]
            v, gb[j] = loss(th, x[dim + j] / unit_b[j], E, y, o, None, 0, g)
            value += v
        if ridge_z or ridge_a:
            value += 0.5 * ridge_z * float((th[:, 1:] ** 2).sum()) + 0.5 * ridge_a * float((th[:, 0] ** 2).sum())
            g[:, 1:] += ridge_z * th[:, 1:]
            g[:, 0] += ridge_a * th[:, 0]
        g = centered(g)
        return value / norm, np.r_[g.ravel() / unit, gb / unit_b, gd / unit_d] / norm

    nit = nfev = 0
    log_ = []
    x = np.r_[np.clip(theta, -bound, bound).ravel() * unit, b * unit_b, d0 * unit_d]
    converged = False
    limits = [(-bound * u, bound * u) for u in unit] + [(None, None)] * (K + J)
    plan = [(k, True) for k in early] + [(k, False) for k in later]
    s = restarts = 0
    reduced = set()

    def halt(_):  # a failed trial point: the nodes are out of date, choose them again
        if failures[0] > known:
            raise StopIteration

    while s < len(plan):
        k, first = plan[s]
        k = min(k, steps - nit)
        known = failures[0]
        if k <= 0:
            break
        if first and converged:
            s += 1
            continue
        th = centered((x[:dim] / unit).reshape(-1, r + 1))
        for T in terms_.values():
            if not first and one and isinstance(T, Series):
                T.choose_terms(th) if terms is None else (setattr(T, "terms", terms), T.select(th))
            else:
                T.select(th, first)
        one = moving = first
        converged = False
        best[0] = None
        try:
            res = minimize(
                objective,
                x,
                jac=True,
                method="L-BFGS-B",
                bounds=limits,
                options=dict(maxiter=k, ftol=ftol, gtol=gtol),
                callback=halt,
            )
        except (
            ArithmeticError
        ):  # no finite value at the start (dense small graphs): orders whose three terms have no solution use one
            bad = []
            for m, T in terms_.items():
                if isinstance(T, Series) and T.terms == 3 and not first:
                    try:
                        T.absent(th)
                    except ArithmeticError:
                        T.terms = 1
                        T.heavy = None
                        bad.append(m)
            if not bad:
                raise
            reduced.update(bad)
            continue
        x = res.x
        x[:dim] = centered((x[:dim] / unit).reshape(-1, r + 1)).ravel() * unit
        nit += res.nit
        nfev += res.nfev
        converged = bool(res.success)
        log_.append(
            dict(
                iterations=int(res.nit),
                evaluations=int(res.nfev),
                objective=float(res.fun),
                message=str(res.message),
            )
        )
        if verbose:
            print(
                s,
                res.nit,
                res.nfev,
                f"{res.fun:.12f}",
                res.message,
                {m: T.size() for m, T in terms_.items()},
                f"{perf_counter()-started:.1f}s",
                flush=True,
            )
        if failures[0] > known and restarts < 40:  # not a solution: go on from here with the same step of the plan
            converged = False
            restarts += 1
            continue
        if converged and not first:
            break
        s += 1
    objective(x)  # intercepts at the solution, not at the last trial point
    theta = (x[:dim] / unit).reshape(-1, r + 1)
    beta = {m: float(v) for m, v in betas.items()} | {m: float(x[dim + j] / unit_b[j]) for j, m in enumerate(extra)}
    seconds = perf_counter() - started
    info = dict(
        seconds=seconds,
        iterations=nit,
        evaluations=nfev,
        converged=converged,
        objective=float(res.fun),
        segments=log_,
        nodes={m: T.size() for m, T in terms_.items()},
        distant_trials=failures[0],
        restarts=restarts,
        reduced=sorted(map(str, reduced)),
        delta={m: float(x[dim + K + j] / unit_d[j]) for j, m in enumerate(lift)},
    )
    # Diagnostics outside the clock: change of log Z_1 when the nodes are chosen anew, and the first neglected term.
    drift = 0.0
    for T in terms_.values():
        if isinstance(T, Series):
            old = T.layers[0].value(theta)[0]
            T.layers[0].select(theta)
            drift = max(drift, abs(old - T.layers[0].value(theta)[0]))
    info["drift"] = drift
    if certify:
        info["neglected"] = {m: T.next_term(theta, beta[m]) for m, T in terms_.items() if isinstance(T, Series)}
    return theta, beta, info
