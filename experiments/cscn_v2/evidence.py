"""Reconstruct the nested contact counts and identify examples from complete teams."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .run import OUT, source, storage
from .corpus import R


def trace(kind):
    g = source(kind)
    root = OUT / ('full-four-400' if kind == 'C' else 'local')
    roster = pd.read_csv(root / (kind + '-roster.csv'))
    df = pd.read_csv(R / (kind + '-persons.csv'), float_precision='round_trip')
    reg = pd.read_csv(R / 'registry.csv')
    assert tuple(reg.author_id) == tuple(df.author_id) == g.authors
    selected = set(roster['index'].tolist())
    names = reg.display.to_dict()
    result = {}
    rows = []
    for role in ('Z' if kind == 'C' else 'UV'):
        src = defaultdict(list)
        sets = [defaultdict(set) for _ in range(3)]
        for k, edges in g.observed.items():
            low = k <= 4 if role == 'Z' else max(k) <= 2
            for edge in (edges % g.n).tolist():
                if selected.isdisjoint(edge):
                    continue
                if role == 'Z':
                    a = b = set(edge)
                else:
                    a, b = set(edge[:k[0]]), set(edge[k[0]:])
                    if role == 'V':
                        a, b = b, a
                start = 2 if not low else int(not set(edge) <= selected)
                for i in a & selected:
                    for peers in sets[start:]:
                        peers[i].update(b - {i})
                    if low and role == 'Z':
                        for j in b - {i}:
                            src[i, j].append(tuple(sorted(edge)))
        small, low, full = sets
        counts = df[role + '_support']
        ix = np.array(sorted(small))
        assert set(ix) == set(roster.loc[roster[role + '_small'] > 0, 'index'])
        ranks = sorted(ix, key=lambda i: (-len(full[i]), -counts[i], i))
        d = cdist(*(2 * [df.loc[ix, [role + '_x', role + '_y']].to_numpy()]))
        np.fill_diagonal(d, np.inf)
        neighbors = dict(zip(ix, ix[np.argsort(d, kind='stable')[:, :5]]))
        pairs, indirect, focus, indirect_n = [], [], [], 0
        for rank, i in enumerate(ranks):
            for h, j in enumerate(neighbors[i]):
                a, b, c = (t[i] & t[j] for t in sets)
                assert a <= b <= c
                pairs.append([bool(a), bool(b), bool(c), bool(c - selected)])
                rows.append(dict(role=role, author_id=g.authors[i], neighbor_id=g.authors[j],
                                 neighbor_rank=h + 1, small_shared=len(a), low_shared=len(b),
                                 large_shared=len(c), outside_shared=len(c - selected), low_outside=len(b - selected)))
                if role == 'Z' and j not in full[i]:
                    indirect_n += 1
                    if not a and c:
                        indirect.append((-len(b - selected), rank, h, i, j))
                if rank == 0:
                    focus.append((-len(c), h, names[i], names[j], len(a), len(b), len(c),
                                  len(c - selected), len(b - selected)))
        m = np.array(pairs, dtype=int)
        gain = (m[:, 0] == 0) & (m[:, 2] == 1)
        q = dict(people=len(ix), pairs=len(m), trace=m[:, :3].sum(0).tolist(),
                 gain=int(gain.sum()), focal=int(gain.reshape(-1, 5).any(1).sum()),
                 outside=int(m[gain, 3].sum()), stars=min(focus)[2:])
        if role == 'Z':
            _, rank, h, i, j = min(indirect)
            mids = low[i] & low[j]
            def shortest(a, b):
                return min(src[a, b], key=lambda e: (len(e), e))
            via = min(mids - selected, key=lambda u: (len(shortest(i, u)) + len(shortest(j, u)), u))
            q.update(indirect_pairs=indirect_n, indirect_gain=len(indirect), common=len(mids),
                     external=len(mids - selected), bridge=[names[i], names[via], names[j]],
                     teams=[[names[t] for t in shortest(u, via)] for u in (i, j)])
        result[role] = q
        print(role, q)
    storage.write_json(R / (kind + '-evidence.json'), result)
    if (R / 'outside.csv').exists():
        actual = pd.read_csv(R / 'outside.csv')
        target = pd.DataFrame(rows)
        for x in (actual, target):
            x.sort_values(['role', 'author_id', 'neighbor_rank'], inplace=True)
        pd.testing.assert_frame_equal(actual[actual.role.isin(result)][target.columns].reset_index(drop=True),
                                      target.reset_index(drop=True))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['C', 'D'])
    trace(parser.parse_args().kind)
