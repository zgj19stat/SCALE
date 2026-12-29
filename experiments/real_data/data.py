"""Read the five public CSCN tables. No paper- or author-level data in model weights."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from scale.tensor import order, risk_size

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATA = ROOT / "data" / "CSCN-V2" / "data"
DEFAULT_BASE = ROOT.parent
TABLES = ("authors", "venues", "papers", "paper_authors", "citations")


def config():
    return json.loads((HERE / "config.json").read_text())


def hashes(folder):
    return {name: sha256((folder / (name + ".csv")).read_bytes()).hexdigest() for name in TABLES}


def rows(folder, name, fields):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {name}")
        for r in reader:
            if not all(r.get(f) for f in fields):
                raise ValueError(f"Missing required value in {name} line {reader.line_num}")
            yield r


def layer_name(key):
    return "_".join(map(str, key)) if isinstance(key, tuple) else str(key)


def layer_key(name):
    return tuple(map(int, name.split("_"))) if "_" in name else int(name)


def canonical(edges, width):
    return np.array(sorted(set(edges)), dtype=np.int32).reshape(-1, width)


@dataclass(frozen=True)
class RealGraph:
    authors: tuple
    directed: bool
    observed: dict

    def __post_init__(self):
        if len(set(self.authors)) != self.n or not self.observed:
            raise ValueError("Invalid registry or missing layers")
        for k, arr in self.observed.items():
            if self.directed != isinstance(k, tuple) or not 2 <= order(k) <= self.n:
                raise ValueError(f"Invalid key {k}")
            if arr.dtype != np.int32 or arr.shape != (len(arr), order(k)):
                raise ValueError(f"Invalid shape/dtype for {k}")
            if self.directed:
                a, b = k
                if min(a, b) < 1 or (arr[:, :a] >= self.n).any() or (arr[:, a:] < self.n).any():
                    raise ValueError("Incorrect role encoding")
            if (
                (arr < 0).any()
                or (arr >= self.n * (1 + self.directed)).any()
                or (np.diff(arr, axis=1) <= 0).any()
                or (np.diff(np.sort(arr % self.n, axis=1), axis=1) == 0).any()
                or not np.array_equal(np.unique(arr, axis=0), arr)
            ):
                raise ValueError(f"Invalid members, overlap, row ordering or duplicates in {k}")
            arr.flags.writeable = False

    @property
    def n(self):
        return len(self.authors)

    @property
    def keys(self):
        return sorted(self.observed, key=lambda k: (order(k), k))

    @property
    def counts(self):
        return {k: len(self.observed[k]) for k in self.keys}

    def support(self):
        out = np.zeros(self.n * (1 + self.directed), dtype=np.int64)
        for v in self.observed.values():
            out += np.bincount(v.ravel(), minlength=len(out))
        return out.reshape(-1, self.n)

    def summary(self):
        roles = self.support()
        return dict(
            n=self.n,
            active=int(np.any(roles, axis=0).sum()),
            roles=(roles > 0).sum(axis=1).tolist(),
            incidences=int(roles.sum()),
            positive=sum(self.counts.values()),
            counts={layer_name(k): v for k, v in self.counts.items()},
            risk={layer_name(k): str(risk_size(self.n, k)) for k in self.keys},
        )


def build_graphs(folder, cfg):
    folder = Path(folder)

    def registry(name, key, *required):
        out = {}
        for r in rows(folder, name, (key, *required)):
            if r[key] in out:
                raise ValueError(f"Repeated {key}")
            out[r[key]] = r
        return out

    authors = tuple(sorted(registry("authors", "author_id")))
    idx = {name: i for i, name in enumerate(authors)}
    venues = registry("venues", "venue_id", "field")
    papers = registry("papers", "paper_id", "venue_id", "field", "year")
    if any(row["venue_id"] not in venues for row in papers.values()):
        raise ValueError("Unknown venue")
    members = defaultdict(set)
    stats = Counter()
    for r in rows(folder, "paper_authors", ("paper_id", "author_id")):
        if r["paper_id"] not in papers or r["author_id"] not in idx:
            raise ValueError("Unknown paper or author")
        members[r["paper_id"]].add(idx[r["author_id"]])
        stats["links"] += 1
    c = {m: Counter() for m in range(2, cfg["coauthor_max"] + 1)}
    for group in members.values():
        if len(group) in c:
            c[len(group)][tuple(sorted(group))] += 1
            stats["coauthor_papers"] += 1
    # Author sets are ordered by knowledge flow: cited (tail), citing (head).
    # Keep both-side removal for configs predating this option.
    remove = cfg.get("remove_shared_from", "both")
    if remove not in ("both", "cited", "citing"):
        raise ValueError("remove_shared_from must be both, cited or citing")
    cap = range(1, cfg["citation_max"] + 1)
    d = {(a, b): Counter() for a in cap for b in cap}
    for r in rows(folder, "citations", ("cited_paper_id", "citing_paper_id")):
        stats["citations"] += 1
        src, dst = r["cited_paper_id"], r["citing_paper_id"]
        if src not in papers or dst not in papers:
            raise ValueError("Unknown citation endpoint")
        t, h = members.get(src), members.get(dst)
        if not t or not h:
            stats["missing"] += 1
            continue
        shared = t & h
        if shared:
            stats["overlap"] += 1
            if remove in ("both", "cited"):
                t = t - shared
            if remove in ("both", "citing"):
                h = h - shared
        if not t or not h:
            stats["empty"] += 1
            continue
        key = len(t), len(h)
        if key not in d:
            stats["too_large"] += 1
            continue
        d[key][tuple(sorted(t)) + tuple(i + len(authors) for i in sorted(h))] += 1
        stats["citation_records"] += 1
    graphs, frequencies = {}, {}
    for kind, counts in (("C", c), ("D", d)):
        graphs[kind] = RealGraph(
            authors, kind == "D", {k: canonical(v, order(k)) for k, v in counts.items()}
        )
        frequencies[kind] = {k: np.array([v[e] for e in sorted(v)], np.int32) for k, v in counts.items()}
    return graphs, frequencies, dict(stats)


def support_table(graphs):
    (co,) = graphs["C"].support()
    t, h = graphs["D"].support()
    return np.column_stack((co, t, h))
