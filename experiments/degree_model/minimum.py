"""Smallest retention over all possible hyperedges of one order under the proposal of the degree model."""
from math import comb, exp, expm1, log, log1p
import numpy as np


def minimum_fraction(pilot, truth, m, log_h, beta, budget, epsilon):
    """Search the entire order, pruning only by a convex supporting plane.

    Write x,y for sums of pilot and true degrees. If lambda=a+b exp(x),
    logit(f)=log(expm1(lambda))+log(1+exp(-beta-y)). The first term
    is convex in x since exp(lambda)-1 >= lambda >= b exp(x).
    The second is convex in y. A tangent thus gives an additive lower
    bound. Sorting its vertex contributions bounds every completion
    of a prefix. Bisection tightens the bound but is not required for
    correctness. Leaves use the full inclusion probability.
    """
    n = len(pilot)
    a = budget * epsilon / comb(n, m)
    b = budget * (1 - epsilon) * exp(-log_h)

    def plane(x, y):
        v = b * exp(x)
        u = a + v
        q = exp(-beta-y)
        return (u + log(-expm1(-u)) + log1p(q),
                v / (-expm1(-u)), -q / (1 + q))

    left, right, best = 0., 2., float("inf")
    lower = -best
    ends = [None, None]
    for it in range(28):
        w = (left + right) / 2
        ix = np.argpartition(w * pilot - truth, m-1)[:m]
        x, y = pilot[ix].sum(), truth[ix].sum()
        value, dx, dy = plane(x, y)
        best = min(best, value)
        side = int(dx < -w * dy)
        ends[side] = (x, y)
        if side:
            right = w
        else:
            left = w
        if None not in ends:
            (x0, y0), (x1, y1) = ends
            for _ in range(8):
                x, y = (x0+x1)/2, (y0+y1)/2
                _, dx, dy = plane(x, y)
                if dx > -w * dy:
                    x0, y0 = x, y
                else:
                    x1, y1 = x, y
            value, dx, dy = plane(x, y)
        costs = dx * pilot + dy * truth
        base = value - dx*x - dy*y
        lb = base + np.partition(costs, m-1)[:m].sum()
        if lb > lower:
            lower, intercept, scores = lb, base, costs
        if best - lower < 1e-13:
            break

    order = scores.argsort()
    c = scores[order]
    at, al = pilot[order], truth[order]

    def visit(i, r, bound, x, y):
        nonlocal best
        # Consecutive r cheapest remaining vertices give the completion bound.
        while i <= n-r:
            if bound + sum(c[i:i+r]) > best + 1e-10:
                break
            if r == 1:
                best = min(best, plane(x+at[i], y+al[i])[0])
            else:
                visit(i+1, r-1, bound+c[i], x+at[i], y+al[i])
            i += 1

    if best - lower > 1e-13:
        visit(0, m, intercept, 0., 0.)
    return 1 / (1 + exp(-best))
