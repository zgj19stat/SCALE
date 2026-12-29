"""Check the neighbor overlaps and shared contacts in Section 5 of the paper."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[1] / "results" / "cscn"
EXPECTED = {"Z": (2000, 135, 518, 576), "U": (1175, 466, 838, 1052), "V": (1220, 669, 912, 1094)}


def rows(name):
    with (TABLES / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def peers(graph, role, selected):
    """Shared peers at fixed small size, all vertices and low orders, then all orders."""
    groups = [defaultdict(set) for _ in range(3)]
    n = len(graph["authors"])
    for key in graph.files[2:]:
        if role == "Z":
            low = int(key) <= 4
        else:
            a, b = map(int, key.split("_"))
            low = max(a, b) <= 2
        for edge in (graph[key] % n).tolist():
            team = set(edge)
            if team.isdisjoint(selected):
                continue
            left, right = (team, team) if role == "Z" else (set(edge[:a]), set(edge[a:]))
            if role == "V":
                left, right = right, left
            first = 2 if not low else (0 if team <= selected else 1)
            for i in left & selected:
                for group in groups[first:]:
                    group[i].update(right - {i})
    return groups


def neighbor_overlap(role, positions, summary):
    """Compare the two lists only for authors active in both fits."""
    common = {r["author_id"]: r for r in positions if r["role"] == role and r["full_nn"]}
    n = len(common)
    assert n == int(summary["common"])
    shared = []
    for author, row in common.items():
        large, full = (set(row[k].split("|")) for k in ("large_nn", "full_nn"))
        assert len(large) == len(full) == 5
        assert author not in large | full and large | full <= common.keys()
        shared.append(len(large & full))
        assert shared[-1] == float(row["full_large_shared"])
    mean = sum(shared) / n
    assert np.isclose(mean, float(summary["full_large_nn5"]))
    assert shared.count(0) == int(summary["none"])
    # Each of five fixed names appears in a uniform list with probability 5/(n-1).
    print(f"{role}  shared names per list of five  {sum(shared)}/{n} = {mean:.4f}  "
          f"random expectation 25/{n-1} = {25/(n-1):.4f}")


def report(prepared=None):
    for line in (TABLES / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha256((TABLES / name).read_bytes()).hexdigest() == digest, name
    authors = [r["author_id"] for r in rows("authors")]
    index = {a: i for i, a in enumerate(authors)}
    assert len(index) == len(authors) == 30045
    positions, contacts = rows("balanced-positions"), rows("outside")
    summaries = {r["role"]: r for r in rows("balanced-summary")}
    for role, expected in EXPECTED.items():
        neighbor_overlap(role, positions, summaries[role])
        pairs = [r for r in contacts if r["role"] == role]
        selected = {index[r["author_id"]] for r in positions if r["role"] == role}
        counts = Counter(r["author_id"] for r in pairs)
        assert len(selected) == (400 if role == "Z" else 256)
        assert set(counts.values()) == {5}
        assert len({(r["author_id"], r["neighbor_id"]) for r in pairs}) == len(pairs)
        if prepared is not None:
            with np.load(prepared / ("C.npz" if role == "Z" else "D.npz")) as graph:
                assert list(graph["authors"]) == authors
                groups = peers(graph, role, selected)
        totals = np.zeros(3, dtype=int)
        for row in pairs:
            x, y = index[row["author_id"]], index[row["neighbor_id"]]
            assert x != y and {x, y} <= selected
            num = [int(row[k + "_shared"]) for k in ("small", "low", "large")]
            assert 0 <= num[0] <= num[1] <= num[2]
            if prepared is not None:
                assert num == [len(g[x] & g[y]) for g in groups], (role, x, y)
            totals += np.array(num) > 0
        assert (len(pairs), *totals) == expected
        small, low, large = totals
        added = large - small
        print(f"{role}  {len(pairs)} ordered pairs  {small} -> {low} -> {large}  "
              f"more vertices {(low-small)}/{added} ({(low-small)/added:.1%})  "
              f"higher orders {(large-low)}/{added} ({(large-low)/added:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, help="also recompute all shared counts from C.npz and D.npz")
    report(parser.parse_args().prepared)
