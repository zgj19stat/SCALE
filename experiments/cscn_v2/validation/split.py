"""Outer test masks. Project citing papers before assigning the grouped split."""
import csv
from collections import defaultdict
from hashlib import sha256

import numpy as np

from experiments.real_data.split import Masks, partition

SEEDS = (4101, 4103, 4104, 4105, 4106)
PAPER = 4201
INNER = 4102
FRACTION = 0.10
METHODS = ("scale", "uniform")


def paper_test(paper):
    key = sha256(f"paper|{PAPER}|{paper}".encode("ascii")).digest()
    return int.from_bytes(key[:8], "big") * 10 < 2**64


def citing_papers(graph, data):
    """Map each distinct directed edge to its set of contributing citing papers."""
    def rows(name):
        with (data / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    ids = {name: i for i, name in enumerate(graph.authors)}
    names = defaultdict(set)
    for r in rows("paper_authors"):
        names[r["paper_id"]].add(ids[r["author_id"]])
    papers = defaultdict(set)
    for r in rows("citations"):
        paper = r["citing_paper_id"]
        a = names[r["cited_paper_id"]]
        b = names[paper] - a
        if (len(a), len(b)) in graph.observed:
            edge = tuple(sorted(a)) + tuple(graph.n + i for i in sorted(b))
            papers[edge].add(paper)
    if set(papers) != {tuple(e) for edges in graph.observed.values() for e in edges.tolist()}:
        raise ValueError("Citing-paper projection differs from the prepared graph")
    return dict(papers)


def _rows(x):
    """Exact fixed-width membership keys, including both roles."""
    if x.dtype != np.int32 or x.ndim != 2:
        raise ValueError("Expected canonical int32 edges")
    return np.ascontiguousarray(x).view(np.dtype(("V", 4 * x.shape[1]))).ravel()


class PaperMask:
    """Keep a shared observed pair in training. Hash only absent pairs."""
    inner_seed, outer_seed, fraction = INNER, PAPER, FRACTION

    def __init__(self, graph, papers):
        self.plain = Masks(INNER, PAPER, FRACTION)
        held = {p for group in papers.values() for p in group if paper_test(p)}
        self.changed = {}
        self.overlap = 0
        for key, edges in graph.observed.items():
            groups = [papers[tuple(e)] for e in edges.tolist()]
            select = np.array([p <= held for p in groups], dtype=bool)
            self.overlap += sum(bool(p & held) and not p <= held for p in groups)
            change = select != self.plain.test(key, edges)
            self.changed[key] = np.sort(_rows(edges[change]))
            np.testing.assert_array_equal(self.test(key, edges), select)

    def test(self, key, edges):
        default = self.plain.test(key, edges)
        changed = self.changed[key]
        if not len(changed):
            return default
        rows = _rows(edges)
        idx = np.minimum(changed.searchsorted(rows), len(changed) - 1)
        return default ^ (changed[idx] == rows)

    def fold(self, key, edges):
        return self.plain.fold(key, edges)


def split(graph, seed, papers=None):
    if seed == PAPER and graph.directed and papers is not None:
        mask = PaperMask(graph, papers)
    elif seed in SEEDS:
        mask = Masks(INNER, seed, FRACTION)
    else:
        raise ValueError("Unknown split or missing citing-paper groups")
    return mask, *partition(graph, mask)


def paper_counts(papers, held, mask):
    """For edge splits, how many test pairs share a paper with a training pair?"""
    test = {tuple(e) for edges in held.values() for e in edges.tolist()}
    if isinstance(mask, PaperMask):
        groups = set().union(*(papers[e] for e in test))
        return dict(held_pairs=len(test), duplicate_pairs=mask.overlap, papers=len(groups))
    seen = {p for e, group in papers.items() if e not in test for p in group}
    return dict(held_pairs=len(test), shared_paper=sum(bool(papers[e] & seen) for e in test))
