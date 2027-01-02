"""Possible hyperedges that lie inside a present hyperedge of a higher order."""

from itertools import combinations

import numpy as np


def member(A, B):
    """Marks the rows of A that occur in B as sets. The rows of B are sorted."""
    A, B = np.sort(np.asarray(A, np.int32), axis=1), np.asarray(B, np.int32)
    row = np.dtype((np.void, 4 * A.shape[1]))
    return np.isin(*(np.ascontiguousarray(x).view(row).ravel() for x in (A, B)))


def inside(observed):
    """order -> all sets of this order inside a present hyperedge of a higher order, for orders with a present one among them."""
    out = {}
    for m in sorted(observed):
        parts = [E[:, c] for M, E in observed.items() if M > m for c in map(list, combinations(range(M), m))]
        if parts:
            E = np.unique(np.sort(np.concatenate(parts), axis=1), axis=0).astype(np.int32)
            if member(observed[m], E).any():
                out[m] = E
    return out
