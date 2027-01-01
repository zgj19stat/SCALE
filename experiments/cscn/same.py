"""The authors of a small network in the full likelihood fit to this network and in the SCALE fit to all authors.

    python -m experiments.cscn.same C          after small C --full, maps C
    python -m experiments.cscn.same D

The field of an author is the community label with words in the largest number of the author's titles. Ties go to the
label whose words are rarer in the titles of the corpus. No title enters a fit. Writes same-C.csv (one row per
author and role, with the positions of the best fit of each kind, those of the small network rotated to the others)
and same-C-summary.csv (one row per role, fit and start) with
  field    percentage of the five nearest neighbors, among the same authors, in the author's own field
  chance   percentage of all pairs of these authors in the same field
  titles   rank correlation between closeness and the similarity of titles over all pairs of these authors, where
           the similarity is the cosine between the shares of titles with words of each of the topics
and same-C-fields.csv (one row per role, fit, start and field) with the number of authors of the field and the
percentage of their nearest neighbors in the field.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.cscn import graphs
from experiments.cscn.corpus import corpus, written
from experiments.cscn.themes import COMMUNITIES, VOCAB, match

NEIGHBORS = 5


def compare(z, field, profile):
    """Percentage of the nearest neighbors in the same field, in total and by field, and the rank correlation with the titles."""
    d = np.linalg.norm(z[:, None] - z[None], axis=2)
    np.fill_diagonal(d, np.inf)
    near = np.argsort(d, axis=1, kind="stable")[:, :NEIGHBORS]
    unit = profile / np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-12)
    pairs = np.triu_indices(len(z), 1)
    shared = pd.Series(100 * (field[near] == field[:, None]).mean(1)).groupby(field)
    return dict(
        field=shared.sum().sum() / len(z),
        chance=100 * (field[:, None] == field)[pairs].mean(),
        titles=spearmanr(-d[pairs], (unit @ unit.T)[pairs]).statistic,
    ), shared.agg(authors="size", share="mean").rename_axis("field").reset_index()


def rotate(z, to):
    """Rotation or reflection of z closest to `to`."""
    u, _, v = np.linalg.svd(z.T @ to)
    return z @ u @ v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices="CD")
    kind = p.parse_args().kind
    roles, name = ("Z", "coauthor") if kind == "C" else ("UV", "citation")
    n = graphs.source(kind).n
    registry = pd.read_csv(graphs.OUT / "registry.csv")
    fits = pd.read_csv(graphs.OUT / f"{kind}-authors.csv")
    small, loss = {}, {}
    for path in sorted(graphs.OUT.glob(f"small-{kind}-full-*.npz")):
        f, t = np.load(path), pd.read_csv(path.with_suffix(".csv"))
        ids = f["ids"]
        for s, value in t[t.method == "Full"].set_index("start").loss.items():
            small[s], loss[s] = f[f"Full_{s}"][: 3 * len(roles) * len(ids)].reshape(-1, 3)[:, 1:], value
    large = {s + 1: np.load(graphs.OUT / f"{name}-full-scale-{s}-4.npz")["theta"][:, 1:] for s in range(3)}
    papers, of = corpus()[0], written()
    titles = [[papers[p]["title"] for p in of[registry.author_id[i]]] for i in ids]
    labels = COMMUNITIES[roles[0]]
    rare = -np.array([sum(bool(match(v["title"], k)) for v in papers.values()) for k in labels], float)
    count = np.array([[sum(bool(match(t, k)) for t in own) for k in labels] for own in titles])
    field = np.array([np.lexsort((rare, c))[-1] + 1 if c.any() else 0 for c in count])
    profile = np.array([[np.mean([bool(match(t, [k])) for t in own]) for k in VOCAB] for own in titles])
    rows, table, split = [], [], []
    best = min(loss, key=loss.get)
    for j, r in enumerate(roles):
        own = slice(j * len(ids), (j + 1) * len(ids))
        for fit, z in (("full", {s: v[own] for s, v in small.items()}), ("scale", {s: v[j * n + ids] for s, v in large.items()})):
            for s, v in z.items():
                total, by = compare(v, field, profile)
                rows.append(dict(role=r, fit=fit, start=s, **total))
                split.append(by.assign(role=r, fit=fit, start=s))
            print(*rows[-3:], sep="\n", flush=True)
        at = fits[[f"{r}_x", f"{r}_y"]].to_numpy()[ids]
        few = rotate(small[best][own], at)
        table.append(
            pd.DataFrame(
                dict(
                    role=r, author_id=registry.author_id[ids], name=registry.display[ids], field=field,
                    small_x=few[:, 0], small_y=few[:, 1], large_x=at[:, 0], large_y=at[:, 1],
                )
            )
        )
    pd.concat(table).to_csv(graphs.OUT / f"same-{kind}.csv", index=False)
    pd.DataFrame(rows).to_csv(graphs.OUT / f"same-{kind}-summary.csv", index=False)
    split = pd.concat(split)[["role", "fit", "start", "field", "authors", "share"]]
    split.to_csv(graphs.OUT / f"same-{kind}-fields.csv", index=False)


if __name__ == "__main__":
    main()
