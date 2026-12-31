"""Enumeration and indexing of all possible hyperedges of one order."""
from math import comb

import numpy as np
from numba import njit


@njit(cache=True)
def enumerate_chunk(first, n, count, out):
    edge = first.copy()
    for row in range(count):
        out[row] = edge
        for col in range(len(edge) - 1, -1, -1):
            if edge[col] < n - len(edge) + col:
                edge[col] += 1
                for j in range(col + 1, len(edge)):
                    edge[j] = edge[j - 1] + 1
                break
    return edge


def candidate_chunks(n, m, size=131_072):
    first = np.arange(m, dtype=np.int32)
    total = comb(n, m)
    for start in range(0, total, size):
        count = min(size, total - start)
        out = np.empty((count, m), np.int32)
        first = enumerate_chunk(first, n, count, out)
        yield out


def choose_table(n, m):
    if comb(n, m) > np.iinfo(np.int64).max:
        raise OverflowError(f"Cannot index {comb(n, m)} candidates with 64-bit ranks")
    table = np.zeros((n + 1, m + 1), np.int64)
    for count in range(n + 1):
        for size in range(min(m, count) + 1):
            table[count, size] = min(comb(count, size), np.iinfo(np.int64).max)
    return table


@njit(cache=True)
def _unrank(labels, n, m, table):
    result = np.empty((len(labels), m), np.int32)
    for row, label in enumerate(labels):
        first = 0
        for j in range(m):
            remaining = m - j
            base = table[n - first, remaining]
            lo, hi = first, n - remaining + 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if base - table[n - mid, remaining] <= label:
                    lo = mid
                else:
                    hi = mid
            label -= base - table[n - lo, remaining]
            result[row, j] = lo
            first = lo + 1
    return result


def lex_unrank(labels, n, m):
    return _unrank(labels, n, m, choose_table(n, m))


@njit(cache=True)
def _rank(edges, n, m, table):
    result = np.zeros(len(edges), dtype=np.int64)
    for row, edge in enumerate(edges):
        first = 0
        for col in range(m):
            size = m - col
            result[row] += table[n - first, size] - table[n - edge[col], size]
            first = edge[col] + 1
    return result


def lex_rank(edges, n, m):
    return _rank(edges, n, m, choose_table(n, m))


def full_layer(n, m, positives):
    """All possible hyperedges of one order in batches, with their responses."""
    if comb(n, m) > np.iinfo(np.int64).max:
        raise OverflowError("Full enumeration exceeds the 64-bit index range")
    ranks = np.sort(lex_rank(positives, n, m))
    if len(ranks) != len(np.unique(ranks)):
        raise ValueError("Observed edges must be distinct")

    def batches():
        start = 0
        for edges in candidate_chunks(n, m):
            stop = start + len(edges)
            left, right = np.searchsorted(ranks, (start, stop))
            y = np.zeros(len(edges), dtype=np.bool_)
            y[ranks[left:right] - start] = True
            yield edges, y, np.zeros(len(y)), None
            start = stop

    return batches
