"""The two hypergraphs of CSCN V2, their held-out splits and the common starting value.

    python -m experiments.cscn.graphs          build both hypergraphs and check them against the released counts

Coauthorship ("C") has one hyperedge for every distinct set of two to ten linked authors of a paper.
Citations ("D") have one hyperedge for every distinct ordered pair of the cited team and the citing team
without the authors of the cited team, with one to five authors on each side. Vertices are numbered in the
order of the author identifiers. In the citation arrays the cited authors come first and the citing authors
are numbered from n on.

Results go to the folder named by SCALE_OUTPUT, by default a folder SCALE-output next to the repository.
"""

import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from numba import njit

from scale.generate import rng_for
from scale.likelihood import spectral

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "data" / "CSCN-V2"
RESULTS = ROOT / "results" / "cscn"
OUT = Path(os.environ.get("SCALE_OUTPUT", ROOT.parent / "SCALE-output")).resolve()
SEED, START = 5101, 6101  # random draws of a fit, perturbation of the starting value
SPLITS = (4101, 4103, 4104, 4105, 4106)  # held-out splits
HELD = 0.1  # share of the possible hyperedges held out by a split


@dataclass(frozen=True)
class Hypergraph:
    authors: tuple
    directed: bool
    observed: dict  # order m, or pair of sizes (a, b), to an integer array with one hyperedge per row

    @property
    def n(self):
        return len(self.authors)

    def support(self):
        """Number of hyperedges of every author, by role."""
        roles = 1 + self.directed
        return sum(np.bincount(E.ravel(), minlength=roles * self.n) for E in self.observed.values()).reshape(
            roles, self.n
        )


def rows(table, folder=None):
    with ((folder or RELEASE / "data") / (table + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def release():
    """The manifest of the frozen tables, after a check of their checksums."""
    info = json.loads((RELEASE / "version.json").read_text())
    for name, digest in info["data_sha256"].items():
        if sha256((RELEASE / "data" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the frozen CSCN V2")
    return info


def build():
    info = release()
    authors = tuple(sorted(r["author_id"] for r in rows("authors")))
    index = {a: i for i, a in enumerate(authors)}
    n = len(authors)
    team = defaultdict(set)
    for r in rows("paper_authors"):
        team[r["paper_id"]].add(index[r["author_id"]])
    C = {m: set() for m in range(2, 11)}
    D = {(a, b): set() for a in range(1, 6) for b in range(1, 6)}
    records = dict(C=0, D=0)
    for t in team.values():
        if len(t) in C:
            C[len(t)].add(tuple(sorted(t)))
            records["C"] += 1
    for r in rows("citations"):
        cited, citing = team.get(r["cited_paper_id"], set()), team.get(r["citing_paper_id"], set())
        citing = citing - cited
        k = len(cited), len(citing)
        if k in D:
            D[k].add(tuple(sorted(cited)) + tuple(n + i for i in sorted(citing)))
            records["D"] += 1
    graphs = {
        kind: Hypergraph(
            authors, kind == "D", {k: np.array(sorted(v), dtype=np.int32) for k, v in layers.items()}
        )
        for kind, layers in (("C", C), ("D", D))
    }
    for kind, g in graphs.items():
        found = dict(
            active=int((g.support().sum(0) > 0).sum()),
            distinct=sum(map(len, g.observed.values())),
            layers=len(g.observed),
            records=records[kind],
        )
        if found != info["graphs"][kind]:
            raise ValueError(f"{kind}: {found} differs from the released counts")
    return graphs


@lru_cache(maxsize=2)
def source(kind):
    """The hypergraph, read from a cache that is rebuilt when the tables change."""
    path = OUT / f"hypergraph-{kind}.npz"
    stamp = sha256((RELEASE / "version.json").read_bytes()).hexdigest()
    if not path.exists() or str(np.load(path)["stamp"]) != stamp:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, g in build().items():
            np.savez_compressed(
                OUT / f"hypergraph-{name}.npz",
                stamp=stamp,
                authors=np.array(g.authors),
                **{"_".join(map(str, k)) if g.directed else str(k): E for k, E in g.observed.items()},
            )
    release()
    z = np.load(path)
    layers = [k for k in z.files if k not in ("stamp", "authors")]
    return Hypergraph(
        tuple(z["authors"].tolist()),
        kind == "D",
        {tuple(map(int, k.split("_"))) if kind == "D" else int(k): z[k] for k in layers},
    )


@njit(cache=True, inline="always")
def _mix(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)  # finalizer of SplitMix64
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


@dataclass(frozen=True)
class Mask:
    """Held-out region of a split: a hash of its members holds out each possible hyperedge, present or absent, with probability HELD."""

    seed: int

    def test(self, k, edges):
        tag = 100000 + 1000 * k[0] + k[1] if isinstance(k, tuple) else k
        return _uniform(np.ascontiguousarray(edges, np.int32), np.uint64(tag), np.uint64(self.seed)) < HELD


def split(kind, seed):
    """Mask, training hypergraph and held-out hyperedges of a split."""
    g = source(kind)
    mask = Mask(seed)
    held = {k: mask.test(k, E) for k, E in g.observed.items()}
    return (
        mask,
        Hypergraph(g.authors, g.directed, {k: E[~held[k]] for k, E in g.observed.items()}),
        {k: E[held[k]] for k, E in g.observed.items()},
    )


def initialize(g, seed=START):
    """Perturbed spectral embedding of the hyperedges of order two: degree parameter first, then two coordinates per vertex and role."""
    N = (1 + g.directed) * g.n
    x = spectral(N, g.observed[(1, 1) if g.directed else 2], 2, rng_for(seed, 20))
    x[:, 1:] = np.clip(x[:, 1:], -2.0, 2.0) + rng_for(seed, 25).normal(0.0, 0.05, (N, 2))
    return x


if __name__ == "__main__":
    for kind, g in build().items():
        print(kind, g.n, "authors", {k: len(E) for k, E in g.observed.items()})
