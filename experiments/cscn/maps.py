"""Communities and hubs of the authors, and the layout of the coauthorship map.

    python -m experiments.cscn.maps C          after corpus, communities C and the fits
    python -m experiments.cscn.maps D

The memberships come from `communities.py`. Communities are numbered by decreasing active membership,
jointly over the two roles for citations, and shown if they hold at least 1 percent of the active
vertices. Candidates for the hubs of a community are the members with a word of its label (`themes.py`) in at
least a quarter of their titles. The two hubs are the candidates with the most distinct contacts left after
omitting any one paper (ties: contacts, hyperedges, identifier). Distances in the layout have no fitted scale.
"""

import argparse
import random
from collections import Counter

import igraph as ig
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.cscn import graphs
from experiments.cscn.communities import SHARE, links, positions
from experiments.cscn.corpus import corpus, written
from experiments.cscn.shared import contacts
from experiments.cscn.themes import SHARE as TITLES, match, topics as label

SEED = 4103


def robust(by_paper):
    """Distinct contacts, and the fewest left after omitting one paper."""
    counts = Counter(i for peers in by_paper.values() for i in peers)
    drop = max((sum(counts[i] == 1 for i in peers) for peers in by_paper.values()), default=0)
    return len(counts), len(counts) - drop


def reach(role, ids):
    _, people, of, _, cited, citing = corpus()

    def one(i):
        if role == "Z":
            return robust({p: people[p] - {i} for p in of["Z"].get(i, ())})
        return robust({p: cited[p] for p in of["U"].get(i, ())} if role == "U" else citing.get(i, {}))

    return np.array([one(i) for i in ids], int).T


def layout(M, member, shown):
    """Force-directed layout within each community, scaled to the unit disk."""
    xy = np.full((len(member), 2), np.nan)
    M = (M + M.T).tocsr()
    for c in range(1, shown + 1):
        v = np.flatnonzero(member == c)
        A = M[v][:, v].tocoo()
        up = A.row < A.col
        G = ig.Graph(
            n=len(v),
            edges=list(zip(A.row[up].tolist(), A.col[up].tolist())),
            edge_attrs=dict(weight=A.data[up].tolist()),
        )
        ig.set_random_number_generator(random.Random(SEED + c))
        p = np.array(
            G.layout_fruchterman_reingold(
                weights="weight",
                niter=240,
                grid="grid",
                seed=np.random.default_rng(SEED + c).uniform(-1, 1, (len(v), 2)).tolist(),
            ).coords
        )
        p -= np.median(p, axis=0)
        r = np.linalg.norm(p, axis=1)
        xy[v] = p / np.maximum(r, 1e-10)[:, None] * (np.minimum(r / np.quantile(r, 0.98), 1.06) ** 0.91)[:, None]
    return xy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices="CD")
    kind = p.parse_args().kind
    g = graphs.source(kind)
    n = g.n
    f = np.load(graphs.OUT / f"communities-{kind}.npz")
    best = str(f["best"])
    part = f[best + "_0"]
    active = f["active"]
    z, _ = positions(kind, int(best[5:]))
    size = np.bincount(part)[1:]
    shown = int((size >= SHARE * active.sum()).sum())
    roles = "Z" if kind == "C" else "UV"
    df = pd.read_csv(graphs.OUT / "registry.csv")
    df = df[["author_id", "display"] + [c for c in df if c[0] in roles and c[1] == "_"]]
    low = contacts(g, 2)
    whole = contacts(g, 5 if g.directed else 10)
    topics, hubs = [], []
    papers, of = corpus()[0], written()
    for j, r in enumerate(roles):
        at = slice(j * n, (j + 1) * n)
        member = part[at]
        A, B = (M.T.tocsr() if r == "V" else M for M in (whole, low))
        full, left = reach(r, df.author_id)
        np.testing.assert_array_equal(full, A.getnnz(axis=1))
        few = B.getnnz(axis=1)
        df[[r + "_x", r + "_y"]] = np.where(active[at, None], z[at], np.nan)
        df[r + "_group"] = [r + str(c) if c else "" for c in member]
        df[r + "_shown"] = (member > 0) & (member <= shown)
        df[r + "_contacts"] = full
        df[r + "_robust_contacts"] = left
        df[r + "_contacts_small"] = few
        df[r + "_hub"] = False
        order = np.lexsort((df.author_id, -df[r + "_hyperedges"], -full, -left))
        for c in range(1, shown + 1):
            inside = member == c
            who = []
            for h in order[inside[order]]:
                own = [bool(match(papers[p]["title"], label(r, c))) for p in of[df.author_id[h]]]
                who += [h] * (sum(own) >= TITLES * len(own))
                if len(who) == 2:
                    break
            df.loc[who, r + "_hub"] = True
            topics.append(
                dict(role=r, group=c, members=int(inside.sum()), only_larger=int((inside & (few == 0)).sum()))
            )
            hubs += [
                dict(
                    role=r,
                    group=c,
                    rank=k,
                    author_id=df.author_id[h],
                    name=df.display[h],
                    contacts=int(full[h]),
                    robust_contacts=int(left[h]),
                    contacts_small=int(few[h]),
                    hyperedges=int(df[r + "_hyperedges"][h]),
                )
                for k, h in enumerate(who, 1)
            ]
            print(
                r,
                c,
                topics[-1]["members"],
                topics[-1]["only_larger"],
                [h["name"] for h in hubs[-2:]],
                flush=True,
            )
    if kind == "C":
        df[["Z_map_x", "Z_map_y"]] = layout(links(g, z), part, shown)
        pairs = np.unique(
            np.sort(
                np.concatenate([E[:, list(c)] for m, E in g.observed.items() for c in combinations(range(m), 2)]),
                axis=1,
            ),
            axis=0,
        )
        np.savez_compressed(graphs.OUT / "C-links.npz", i=pairs[:, 0], j=pairs[:, 1])
    df.to_csv(graphs.OUT / f"{kind}-authors.csv", index=False)
    pd.DataFrame(topics).to_csv(graphs.OUT / f"{kind}-topics.csv", index=False)
    pd.DataFrame(hubs).to_csv(graphs.OUT / f"{kind}-hubs.csv", index=False)


if __name__ == "__main__":
    main()
