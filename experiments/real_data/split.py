"""Deterministic masks for every possible canonical edge, including absent edges."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .data import RealGraph


@njit(cache=True, inline="always")
def _mix(x):
    # SplitMix64 finalizer for a reproducible statistical partition.
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _uniform(edges, tag, seed):
    base = _mix(seed ^ _mix(tag))
    out = np.empty(len(edges))
    for i, row in enumerate(edges):
        v = base
        for x in row:
            v = _mix(v ^ (np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)))
        out[i] = (v >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return out


def uniforms(key, edges, seed):
    tag = 100000 + key[0] * 1000 + key[1] if isinstance(key, tuple) else key
    return _uniform(edges, np.uint64(tag), np.uint64(seed))


@dataclass(frozen=True)
class Masks:
    inner_seed: int
    outer_seed: int
    fraction: float = 0.0

    def __post_init__(self):
        if self.inner_seed == self.outer_seed or not 0 <= self.fraction < 1:
            raise ValueError("Use distinct seeds and a valid test fraction")

    def test(self, key, edges):
        if self.fraction == 0:
            return np.zeros(len(edges), bool)
        return uniforms(key, edges, self.outer_seed) < self.fraction

    def fold(self, key, edges):
        return (uniforms(key, edges, self.inner_seed) < 0.5).astype(np.intp)


def partition(graph, masks):
    train, test = {}, {}
    for k, edges in graph.observed.items():
        held = masks.test(k, edges)
        train[k], test[k] = edges[~held], edges[held]
    return RealGraph(graph.authors, graph.directed, train), test
