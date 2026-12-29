"""Section 5 and Supplement D. Run after preparing the two frozen graphs."""
from itertools import combinations, permutations
from math import comb, log, log1p
import random
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from experiments.cscn_v2 import projection as pj, run
from experiments.cscn_v2.validation import split
from paper.cscn import peers


def reference_loss():
    graph = run.source('C')
    bounds = pd.read_csv(run.R/'validation/loss-bounds.csv')
    for seed in split.SEEDS:
        _, train, test = split.split(graph, seed)
        positive = negative = 0.
        for m in range(5, 11):
            n = comb(graph.n, m)
            p = len(train.observed[m]) / ((1 - split.FRACTION) * n)
            positive -= len(test[m]) * log(p)
            negative -= (split.FRACTION * n - len(test[m])) * log1p(-p)
        rows = bounds[bounds.seed == seed]
        record = dict(seed=seed, constant_estimate=positive + negative,
                      scale_present=rows[rows.order >= 5].scale_positive.sum())
        for lo, hi in ((2, 8), (5, 8), (2, 10), (5, 10)):
            y = rows[rows.order.between(lo, hi)]
            record[f'ratio_{lo}_{hi}'] = ((y.uniform_positive.sum() + y.uniform_lower.sum()) /
                                           (y.scale_positive.sum() + y.scale_upper.sum()))
        yield record


def contacts(authors):
    idx = {name: i for i, name in enumerate(authors.author_id)}
    data = pd.read_csv(run.R/'balanced-positions.csv', keep_default_na=False)
    for role in 'ZUV':
        rows = data[data.role == role]
        selected = {idx[x] for x in rows.author_id}
        with np.load(run.OUT/'prepared'/('C.npz' if role == 'Z' else 'D.npz')) as graph:
            assert tuple(graph['authors']) == tuple(authors.author_id)
            groups = peers(graph, role, selected)
        active = rows[rows.full_nn != '']
        for which in (['large_nn', 'full_nn'] if role == 'Z' else ['large_nn', 'all']):
            if which == 'all':
                pairs = permutations([idx[x] for x in active.author_id], 2)
            else:
                pairs = ((idx[row.author_id], idx[x]) for row in active.itertuples()
                         for x in getattr(row, which).split('|'))
            counts = np.zeros(3, int)
            total = 0
            for x, y in pairs:
                counts += [not group[x].isdisjoint(group[y]) for group in groups]
                total += 1
            yield dict(role=role, pairs=which, total=total, small=counts[0],
                       expanded=counts[1], full=counts[2])


def seeds(authors):
    matrix = pj.adjacency('C', 'scale')
    graph = pj.to_ig(matrix)
    active = matrix.getnnz(axis=1) > 0
    assert len(authors) == len(active)
    groups, quality = {}, {}
    for seed in range(4104, 4144):
        pj.ig.set_random_number_generator(random.Random(seed))
        partition = graph.community_leiden(objective_function='modularity', weights='weight',
                                           resolution=.5, n_iterations=-1)
        groups[seed] = np.asarray(partition.membership)[active]
        quality[seed] = partition.quality
    for i, j in combinations(groups, 2):
        yield dict(first=i, second=j, quality_first=quality[i], quality_second=quality[j],
                   ari=adjusted_rand_score(groups[i], groups[j]))


if __name__ == '__main__':
    authors = pd.read_csv(run.R/'authors.csv')
    dest = run.OUT/'reported'
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in [('loss-comparisons', reference_loss()), ('contact-comparisons', contacts(authors)),
                          ('partition-seeds', seeds(authors))]:
        table = pd.DataFrame(records)
        table.to_csv(dest/(name+'.csv'), index=False)
        print(name, table.describe().loc[['min', '50%', 'max']] if name == 'partition-seeds' else table)
