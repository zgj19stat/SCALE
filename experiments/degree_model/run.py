"""Check of Theorems 4 and 5 under the degree model (degree model section of the supplement).

    python experiments/degree_model/run.py N [--replications 1-1000] [--workers 4] [--out FILE]

N is 500, 1000, 2000 or 4000. Orders two through five with mean degrees d_{n,2} = d_{n,3} = d_{n,4} = n^{1/2} and
d_{n,5} = n^{-1/4}, so that the highest order is sparser than any fixed mean degree allows. The degree parameters
are normal with standard deviation 0.5, centered and fixed across replications. Every dyad is retained and orders
three through five are sampled at budget ratio 4 with uniform weight 0.2, no thinning and one quadrature node, as
in Section 3.2 of the article. Each pilot and final fit is the maximizer of the corrected likelihood subject to
centering, found by Newton's method. If there is none, because a vertex belongs to no present hyperedge, the fit
takes zero degree parameters, the fixed feasible value of Section 3.2. Uniform sampling uses the same graphs and budgets.

Each row gives one replication and method: the largest error over the vertices, the share of vertices whose 95%
Wald interval covers, coverage and standardized errors for ten evaluation vertices, coverage of the log odds of ten
evaluation hyperedges per order with and without the intercept term, the smallest information fraction and the
fitting time.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from math import comb, exp, log, sqrt
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import expit  # noqa: E402

from scale.design import ProductProposal, UniformEdges, draw_from_suffix, sample, suffix_masses  # noqa: E402
from scale.generate import rng_for  # noqa: E402

from experiments.degree_model.minimum import minimum_fraction

SEED = 20261211
ORDERS = (2, 3, 4, 5)
GAMMA, EPSILON, Z95 = 4., .2, 1.959963984540054
EVALUATION = 10
SIZES = (500, 1000, 2000, 4000)


@njit(cache=True)
def leave_one_out(a, h):
    """e_h(a without i) for every i, by forward and backward tables."""
    n = len(a)
    back = np.zeros((n + 1, h + 1))
    back[:, 0] = 1.
    for i in range(n - 1, -1, -1):
        for j in range(1, h + 1):
            back[i, j] = back[i + 1, j] + a[i] * back[i + 1, j - 1]
    front = np.zeros(h + 1)
    front[0] = 1.
    out = np.zeros(n)
    for i in range(n):
        for j in range(h + 1):
            out[i] += front[j] * back[i + 1, h - j]
        for j in range(h, 0, -1):
            front[j] += a[i] * front[j - 1]
    return out


def power_sums(alpha, beta, m, terms=60):
    """Expected degrees and full information of order m, by the series of p and p(1 - p) in the odds."""
    n = len(alpha)
    if m == 2:
        p = expit(beta + alpha[:, None] + alpha[None, :])
        np.fill_diagonal(p, 0.)
        return p.sum(1), (p * (1 - p)).sum(1)
    degree, information = np.zeros(n), np.zeros(n)
    for k in range(1, terms):
        a = np.exp(k * (alpha + beta / m))
        term = a * leave_one_out(a, m - 1)
        degree += (-1)**(k - 1) * term
        information += (-1)**(k - 1) * k * term
        if term.max() < 1e-12 * degree.max():
            return degree, information
    raise ArithmeticError("The odds are too large for the series")


class Truth:
    """Fixed degree parameters, intercepts solving the mean degrees, and evaluation targets."""

    def __init__(self, n):
        self.n = n
        self.d = {m: sqrt(n) if m < 5 else n**-.25 for m in ORDERS}
        self.mu = {m: n * self.d[m] / m for m in ORDERS}
        rng = rng_for(SEED + 400_000 + n, 1)
        alpha = rng.normal(0, .5, n)
        self.alpha = alpha - alpha.mean()
        self.beta = {}
        for m in ORDERS:
            start = log(self.mu[m] / comb(n, m))
            f = lambda b: power_sums(self.alpha, b, m)[0].sum() / m - self.mu[m]
            self.beta[m] = brentq(f, start - 3, start + .5, xtol=1e-10)
        moments = [power_sums(self.alpha, self.beta[m], m) for m in ORDERS]
        self.degree = sum(x[0] for x in moments)
        self.information = sum(x[1] for x in moments)
        order = np.argsort(self.degree)
        self.vertices = order[(n * (np.arange(EVALUATION) + .5) / EVALUATION).astype(int)]
        self.members = {}
        for m in ORDERS:
            uniform = UniformEdges(n, m).draw(rng_for(SEED + 400_000 + n, 32, m), 1_000_000)
            ranked = np.argsort(self.alpha[uniform].sum(1), kind="stable")
            index = np.round((len(uniform) - 1) * np.linspace(.05, .999, EVALUATION)).astype(int)
            self.members[m] = uniform[ranked[index]]
        a = np.exp(self.alpha)
        self.shift = a.max()
        self.tables = {m: suffix_masses(a / self.shift, m) for m in ORDERS if m > 2}
        self.log_e = {m: log(t[0, m]) + m * log(self.shift) for m, t in self.tables.items()}

    def layer(self, m, rng):
        """Independent Bernoulli responses: a Poisson number of odds-proportional draws, thinned to the hazard."""
        if m == 2:
            i, j = np.triu_indices(self.n, 1)
            keep = rng.random(len(i)) < expit(self.beta[2] + self.alpha[i] + self.alpha[j])
            return np.column_stack((i[keep], j[keep])).astype(np.int32)
        count = rng.poisson(exp(self.beta[m] + self.log_e[m]))
        edges = draw_from_suffix(self.tables[m], rng.random((count, m)))
        eta = self.beta[m] + self.alpha[edges].sum(1)
        edges = edges[rng.random(count) < np.logaddexp(0., eta) * np.exp(-eta)]
        return np.unique(edges, axis=0)


@njit(cache=True)
def sampled_terms(alpha, beta, edges, y, offset, score, information, v):
    """Add one sampled order to the score and the diagonal information. Return the intercept terms."""
    g0 = h0 = loss = 0.
    m = edges.shape[1]
    for row in range(len(edges)):
        eta = beta + offset[row]
        for k in range(m):
            eta += alpha[edges[row, k]]
        p = 1. / (1. + np.exp(-eta))
        r = (1. if y[row] else 0.) - p
        v[row] = p * (1. - p)
        loss += (eta if y[row] else 0.) - np.logaddexp(0., eta)
        g0 += r
        h0 += v[row]
        for k in range(m):
            score[edges[row, k]] += r
            information[edges[row, k]] += v[row]
    return g0, h0, loss


@njit(cache=True)
def sampled_product(edges, v, x0, x, out):
    total = 0.
    m = edges.shape[1]
    for row in range(len(edges)):
        s = x0
        for k in range(m):
            s += x[edges[row, k]]
        s *= v[row]
        total += s
        for k in range(m):
            out[edges[row, k]] += s
    return total


class NoMaximizer(ArithmeticError):
    """The corrected likelihood has no finite maximizer."""


class Likelihood:
    """Corrected likelihood of the degree model with all dyads and the retained sets of the sampled orders."""

    def __init__(self, n, dyads):
        self.n = n
        self.degree2 = np.bincount(dyads.ravel(), minlength=n).astype(float)
        self.count2 = len(dyads)
        self.layers = []

    def add(self, m, edges, y, offset):
        self.layers.append((m, edges, y, offset))

    def evaluate(self, beta, alpha):
        n = self.n
        eta = beta[0] + alpha[:, None] + alpha[None, :]
        p = expit(eta)
        np.fill_diagonal(p, 0.)
        loss = beta[0] * self.count2 + self.degree2 @ alpha + .5 * (np.log1p(-p).sum())
        g = self.degree2 - p.sum(1)
        w = p * (1 - p)
        info = w.sum(1)
        g0, h0 = [.5 * g.sum()], [.5 * info.sum()]
        vs = []
        for j, (_, edges, y, offset) in enumerate(self.layers, 1):
            v = np.empty(len(edges))
            a, b, c = sampled_terms(alpha, beta[j], edges, y, offset, g, info, v)
            vs.append(v)
            g0.append(a)
            h0.append(b)
            loss += c
        return loss, np.array(g0), g, np.array(h0), info, w, vs

    def product(self, w, vs, info2, h0, x0, x):
        """Information matrix times (x0, x)."""
        out = w @ x + info2 * (x + x0[0])
        out0 = np.empty(len(x0))
        out0[0] = h0[0] * x0[0] + info2 @ x
        for j, (_, edges, _, _) in enumerate(self.layers, 1):
            out0[j] = sampled_product(edges, vs[j - 1], x0[j], x, out)
        return out0, out

    def maximize(self, beta, alpha, *, tolerance=1e-8, steps=60):
        if not degrees(self).all():
            raise NoMaximizer("A vertex belongs to no hyperedge")
        beta, alpha = np.array(beta, float), alpha - alpha.mean()
        value = self.evaluate(beta, alpha)
        k = len(beta)
        for iteration in range(1, steps + 1):
            loss, g0, g, h0, info, w, vs = value
            info2 = w.sum(1)
            # Preconditioned conjugate gradients on the centered space.
            scale = np.r_[h0, info]

            def project(x):
                x = x.copy()
                x[k:] -= x[k:].mean()
                return x

            def precondition(r):
                z = r / scale
                z[k:] -= (z[k:].sum() / (1 / info).sum()) / info
                return z

            r = project(np.r_[g0, g])
            step = np.zeros(k + self.n)
            z = precondition(r)
            direction, rz, size = z.copy(), r @ z, r @ z
            for _ in range(200):
                a, b = self.product(w, vs, info2, h0, direction[:k], direction[k:])
                image = project(np.r_[a, b])
                length = rz / (direction @ image)
                step += length * direction
                r -= length * image
                z = precondition(r)
                new = r @ z
                if new <= 1e-16 * size:
                    break
                direction = z + new / rz * direction
                rz = new
            largest = np.abs(step).max()
            fraction = min(1., 2. / largest)
            while True:
                trial = beta + fraction * step[:k], alpha + fraction * step[k:]
                value = self.evaluate(*trial)
                if value[0] >= loss - 1e-9 * abs(loss):
                    break
                fraction /= 2
                if fraction < 1e-6:
                    raise ArithmeticError("Newton's method did not increase the likelihood")
            beta, alpha = trial
            if largest < tolerance:
                return beta, alpha, value, iteration
        raise NoMaximizer("Newton's method did not converge")


def degrees(model):
    """Number of retained present hyperedges of each vertex."""
    return model.degree2 + sum(np.bincount(e[y].ravel(), minlength=model.n) for _, e, y, _ in model.layers)


def empirical_intercept(count, total):
    return log((count + .5) / (total - count + .5))


def fit(truth, observed, method, seed, *, diagnostics_only=False):
    """Pilots, designs and final fit. Return the estimate, its information and the design diagnostics."""
    n = truth.n
    start = perf_counter()
    model = Likelihood(n, observed[2])
    fallbacks = 0

    def solve(beta, alpha):
        """The maximizer, or the empirical intercepts with zero degree parameters if there is none."""
        nonlocal fallbacks
        try:
            return model.maximize(beta, alpha)[:3]
        except NoMaximizer:
            fallbacks += 1
            beta = np.array([empirical_intercept(len(observed[m]), comb(n, m)) for m in ORDERS[:len(beta)]])
            return beta, np.zeros(n), model.evaluate(beta, np.zeros(n))

    alpha = np.log(model.degree2 + .5)
    beta, alpha, value = solve([empirical_intercept(len(observed[2]), comb(n, 2))], alpha - alpha.mean())
    fractions, pilot_errors = [], []
    for m in ORDERS[1:]:
        pilot_errors.append(np.abs(alpha - truth.alpha).max())
        if method == "scale":
            proposal = ProductProposal(alpha, np.zeros((n, 1)), m, rng_for(seed, 21, m), epsilon=EPSILON, grid=1)
            fractions.append(minimum_fraction(alpha, truth.alpha, m, proposal.log_H, truth.beta[m],
                                              GAMMA * truth.mu[m], EPSILON))
        else:
            proposal = UniformEdges(n, m)
            max_p = expit(truth.beta[m] + np.sort(truth.alpha)[-m:].sum())
            pi = -np.expm1(-GAMMA * truth.mu[m] / comb(n, m))
            fractions.append(pi / (max_p + (1 - max_p) * pi))
        if diagnostics_only and m == ORDERS[-1]:
            return min(fractions), max(pilot_errors), fallbacks
        edges, y, offset, _, _ = sample(proposal, observed[m], GAMMA * truth.mu[m], rng_for(seed, 23, m))
        model.add(m, edges, y, offset)
        beta = np.r_[beta, empirical_intercept(len(observed[m]), comb(n, m))]
        before = fallbacks
        beta, alpha, value = solve(beta, np.log(degrees(model) + .5) if not alpha.any() else alpha)
        final_fallback = fallbacks - before
    return (beta, alpha, value[3], value[4], min(fractions), pilot_errors, perf_counter() - start,
            fallbacks - final_fallback, final_fallback)


def replicate(n, r):
    global TRUTH
    if "TRUTH" not in globals() or TRUTH.n != n:
        TRUTH = Truth(n)
    truth, seed = TRUTH, SEED + r
    observed = {m: truth.layer(m, rng_for(seed, 10, m)) for m in ORDERS}
    rows = []
    for method in map(str, rng_for(seed, 51).permutation(("scale", "uniform"))):
        beta, alpha, h0, info, fraction, pilot_errors, seconds, pilots, finals = fit(truth, observed, method, seed)
        z = (alpha - truth.alpha) * np.sqrt(info)
        row = dict(n=n, replication=r, method=method, seconds=seconds,
                   max_error=np.abs(alpha - truth.alpha).max(), max_pilot_error=max(pilot_errors),
                   covered_share=np.mean(np.abs(z) < Z95),
                   se_ratio=np.sqrt(truth.information / info).mean(),
                   se_ratio_max=np.sqrt(truth.information / info).max(), min_fraction=fraction,
                   pilot_fallbacks=pilots, final_fallback=finals)
        row |= {f"z{i}": v for i, v in enumerate(z[truth.vertices], 1)}
        for j, m in enumerate(ORDERS):
            e = truth.members[m]
            error = beta[j] - truth.beta[m] + (alpha - truth.alpha)[e].sum(1)
            variance = (1 / info)[e].sum(1)
            row[f"covered_vertex_{m}"] = np.mean(np.abs(error) < Z95 * np.sqrt(variance))
            row[f"covered_{m}"] = np.mean(np.abs(error) < Z95 * np.sqrt(variance + 1 / h0[j]))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("n", type=int, choices=SIZES)
    parser.add_argument("--replications", default="1-1000")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "results" / "degree_model" / f"n{args.n}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    first, _, last = args.replications.partition("-")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, \
            gzip.open(out, "wt", newline="") as stream:
        jobs = [pool.submit(replicate, args.n, r) for r in range(int(first), int(last or first) + 1)]
        writer = None
        for job in jobs:
            for row in job.result():
                if writer is None:
                    writer = csv.DictWriter(stream, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow({k: repr(float(v)) if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
        print(f"n {args.n}: {len(jobs)} replications", flush=True)


if __name__ == "__main__":
    main()
