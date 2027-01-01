"""Communities of the two fitted networks, combined over repeated runs of the Leiden algorithm.

    python -m experiments.cscn.communities C [--starts 0 1 2] [--runs 60]
    python -m experiments.cscn.communities D

Every present hyperedge links its authors (C) or the authors on its two sides (D). Its weight is
sigmoid(interaction)/(m-1) or sigmoid(interaction)/(ab), at the fitted positions. For citations the interaction
is the log odds without the intercept and without the activities. One run of the Leiden
algorithm depends on the random order of the vertices. We therefore run it with many seeds, keep the links
whose endpoints share a community in at least half of the runs, multiply their weights by that share, and
repeat until all runs agree. Authors without a stable place in a large community end in small ones.

The output holds the partition from each start for two disjoint sets of seeds, the partition with all
weights sigmoid = 1, which uses no model, and the adjusted Rand indices between them. The article shows the
partition from the start with the smallest objective.
"""

import argparse, json, random
from itertools import combinations
from multiprocessing import Pool

import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit
from sklearn.metrics import adjusted_rand_score

from experiments.cscn import graphs
from experiments.cscn.citation_fit import BASIS

RESOLUTION = dict(C=0.3, D=1.0)
SHARE = 0.01


def links(graph, z=None):
    """Weighted links as a sparse upper triangular matrix; the citing roles are numbered from n on."""
    I, J, V = [], [], []
    for k, E in graph.observed.items():
        E = np.asarray(E)
        w = np.ones(len(E))
        if graph.directed:
            pairs = [(i, j) for i in range(k[0]) for j in range(k[0], sum(k))]
            scale = k[0] * k[1]
            if z is not None:
                x = z[E].sum(1) @ BASIS[:, 1:].T
                w = expit(np.logaddexp.reduce(x, axis=1) - np.log(len(BASIS)))
        else:
            pairs = list(combinations(range(k), 2))
            scale = k - 1
            if z is not None:
                v = z[E]
                w = expit(((v.sum(1) ** 2).sum(1) - (v**2).sum((1, 2))) / (2 * np.sqrt(k * (k - 1))))
        for i, j in pairs:
            I.append(np.minimum(E[:, i], E[:, j]))
            J.append(np.maximum(E[:, i], E[:, j]))
            V.append(w / scale)
    N = (1 + graph.directed) * graph.n
    M = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N, N))
    M.sum_duplicates()
    return M


def leiden(n, I, J, w, seeds, resolution):
    G = ig.Graph(n=n, edges=list(zip(I.tolist(), J.tolist())), edge_attrs=dict(weight=w.tolist()))
    out = []
    for s in seeds:
        ig.set_random_number_generator(random.Random(s))
        out.append(
            np.array(
                G.community_leiden(
                    objective_function="modularity", weights="weight", resolution=resolution, n_iterations=-1
                ).membership
            )
        )
    return out


def consensus(M, block, runs, resolution, rounds=10):
    I, J, w = M.row, M.col, M.data
    first = parts = leiden(M.shape[0], I, J, w, range(10_000 * block, 10_000 * block + runs), resolution)
    keep = np.ones(len(I), bool)
    for r in range(1, rounds + 1):
        a = np.mean([p[I] == p[J] for p in parts], axis=0)
        if r > 1 and (((a < 1e-9) | (a > 1 - 1e-9)) | ~keep).all():
            break
        keep = a >= 0.5
        parts = leiden(
            M.shape[0],
            I[keep],
            J[keep],
            (a * w)[keep],
            range(10_000 * block + 100 * r, 10_000 * block + 100 * r + max(runs // 3, 5)),
            resolution,
        )
    return parts[0], first, r


def ordered(p, active):
    """Community numbers by decreasing active membership, zero for vertices without a hyperedge."""
    size = np.bincount(p[active], minlength=p.max() + 1)
    rank = np.empty(len(size), int)
    rank[np.lexsort((np.arange(len(size)), -size))] = np.arange(1, len(size) + 1)
    return np.where(active, rank[p], 0)


def positions(kind, start):
    f = np.load(graphs.OUT / f"{'coauthor' if kind == 'C' else 'citation'}-full-scale-{start}-4.npz")
    info = json.loads(str(f["info"]))
    return f["theta"][:, 1:], float(
        info["penalized"] if "penalized" in info else info["objective"]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices="CD")
    p.add_argument("--starts", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--runs", type=int, default=60)
    p.add_argument("--processes", type=int, default=4)
    a = p.parse_args()
    graph = graphs.source(a.kind)
    N = (1 + graph.directed) * graph.n
    active = np.zeros(N, bool)
    res = RESOLUTION[a.kind]
    parts, info, _single = {}, [], {}
    for E in graph.observed.values():
        active[np.unique(E)] = True
    sources = {"flat": None} | {f"start{s}": positions(a.kind, s) for s in a.starts}
    best = min((s for s in sources if s != "flat"), key=lambda s: sources[s][1])
    weights = {name: links(graph, None if z is None else z[0]) for name, z in sources.items()}
    with Pool(a.processes) as pool:
        jobs = {
            (name, block): pool.apply_async(consensus, (weights[name], block, a.runs, res))
            for name in sources
            for block in (0, 1)
        }
        for (name, block), job in jobs.items():
            z = sources[name]
            q, first, rounds = job.get()
            q = ordered(q, active)
            parts[f"{name}_{block}"] = q
            size = np.bincount(q)[1:]
            shown = int((size >= SHARE * active.sum()).sum())
            one = [adjusted_rand_score(first[i][active], first[j][active]) for i in range(6) for j in range(i)]
            row = dict(
                kind=a.kind,
                weights=name,
                block=block,
                objective=None if z is None else z[1],
                rounds=rounds,
                shown=shown,
                covered=int(size[:shown].sum()),
                active=int(active.sum()),
                single_run_ari=float(np.mean(one)),
            )
            if graph.directed:
                u, v = q[: graph.n], q[graph.n :]
                both = (u > 0) & (v > 0) & (u <= shown) & (v <= shown)
                row |= dict(both=int(both.sum()), same=int((u == v)[both].sum()))
            info.append(row)
            print(row, flush=True)
    keys = list(parts)
    ari = pd.DataFrame(
        [[adjusted_rand_score(parts[i][active], parts[j][active]) for j in keys] for i in keys], keys, keys
    )
    np.savez(graphs.OUT / f"communities-{a.kind}.npz", best=best, active=active, **parts)
    pd.DataFrame(info).to_csv(graphs.OUT / f"communities-{a.kind}.csv", index=False)
    ari.to_csv(graphs.OUT / f"communities-{a.kind}-ari.csv")
    print("best", best)
    print(ari.round(3).to_string())


if __name__ == "__main__":
    main()
