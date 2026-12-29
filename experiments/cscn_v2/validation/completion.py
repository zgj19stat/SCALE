"""Table D.5. One query per author position on a distinct test hyperedge."""
from collections import defaultdict
from math import sqrt

import numpy as np
from numba import njit

from experiments.real_data.split import _mix
from .split import METHODS, PAPER


@njit(cache=True)
def _candidates(n, head, context, tag, seed, fraction):
    # Evaluate the same hash as Masks.test without constructing an n by m matrix.
    result = np.empty(n, np.int32)
    count = 0
    step = np.uint64(0x9E3779B97F4A7C15)
    base = _mix(seed ^ _mix(tag))
    for j in range(n):
        x = j + n if head else j
        h = base
        placed = False
        for c in context:
            if c == j or c == j + n:
                break
            if not placed and x < c:
                h = _mix(h ^ (np.uint64(x) + step))
                placed = True
            h = _mix(h ^ (np.uint64(c) + step))
        else:
            if not placed:
                h = _mix(h ^ (np.uint64(x) + step))
            if (h >> np.uint64(11)) * (1.0 / 9007199254740992.0) < fraction:
                result[count] = x
                count += 1
    return result[:count].copy()


def candidates(n, key, ctx, answer, mask, known):
    tag = 100000 + key[0] * 1000 + key[1] if isinstance(key, tuple) else key
    pool = _candidates(n, answer >= n, ctx, np.uint64(tag),
                       np.uint64(mask.outer_seed), mask.fraction)
    # Known answers in a paper split can override their edge hash. Keep just
    # this answer, irrespective of its hash. All other candidates are absences.
    excluded = known - {answer}
    if excluded:
        pool = pool[~np.isin(pool, list(excluded))]
    j = np.searchsorted(pool, answer)
    if j == len(pool) or pool[j] != answer:
        if mask.outer_seed != PAPER:
            raise ValueError("Test answer outside the expected hash partition")
        pool = np.insert(pool, j, answer)
    return pool, j


def score(fit, key, pool, ctx):
    # Context-only terms are constant. For citations the fitted odds increase
    # strictly in this interaction, even when a sigmoid rounds to one.
    if isinstance(key, tuple):
        return fit.w[pool] @ np.prod(fit.w[ctx], axis=0) / sqrt(len(ctx) + 1)
    z = fit.theta
    return z[pool, 0] + z[pool, 1:] @ z[ctx, 1:].sum(axis=0) / sqrt(key * (key - 1))


def top_ten(scores, j):
    better = np.count_nonzero(scores > scores[j])
    tied = np.count_nonzero(scores == scores[j])
    return min(1., max(0., (10 - better) / tied))


def win(scores, j, same):
    others = scores[same]
    return (np.count_nonzero(others < scores[j]) +
            0.5 * np.count_nonzero(others == scores[j])) / len(others)


def summarize(train, held, mask, fits, papers=None):
    """Return additive query totals only. Paper weighting uses distinct (pair,paper) links."""
    roles = "UV" if train.directed else "Z"
    freq = train.support().ravel()
    totals = {r: dict(queries=0, candidates=0, eligible=0, scale_hits=0., uniform_hits=0.,
                      frequency_hits=0., scale_wins=0., uniform_wins=0.) for r in roles}
    by_paper = {r: defaultdict(lambda: np.zeros(3)) for r in roles}
    for key, test in held.items():
        answers = defaultdict(set)
        for e in map(tuple, test.tolist()):
            for j, x in enumerate(e):
                answers[e[:j] + e[j+1:]].add(x)
        if mask.outer_seed == PAPER:
            for e in map(tuple, train.observed[key].tolist()):
                for j, x in enumerate(e):
                    ctx = e[:j] + e[j+1:]
                    if ctx in answers:
                        answers[ctx].add(x)
        for row in test:
            edge = tuple(row.tolist())
            for slot, x in enumerate(edge):
                role = roles[int(x >= train.n)]
                result = totals[role]
                ctx = np.delete(row, slot)
                pool, j = candidates(train.n, key, ctx, x, mask, answers[tuple(ctx)])
                f = freq[pool]
                same = f == f[j]
                same[j] = False
                eligible = f[j] > 0 and same.any()
                result["queries"] += 1
                result["candidates"] += len(pool)
                result["frequency_hits"] += top_ten(f, j)
                result["eligible"] += int(eligible)
                wins = []
                for method in METHODS:
                    scores = score(fits[method], key, pool, ctx)
                    result[method + "_hits"] += top_ten(scores, j)
                    if eligible:
                        wins.append(win(scores, j, same))
                        result[method + "_wins"] += wins[-1]
                if eligible and mask.outer_seed == PAPER:
                    for p in papers[edge]:
                        by_paper[role][p] += (1, *wins)
    for role, groups in by_paper.items():
        if groups:
            x = np.array([groups[p] for p in sorted(groups)])
            avg = (x[:, 1:] / x[:, :1]).mean(axis=0)
            totals[role].update(eligible_papers=len(groups), paper_scale=avg[0], paper_uniform=avg[1])
    return totals
