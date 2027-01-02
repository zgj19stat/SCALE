"""The coauthorship fits with nesting effects, against the reported fit.

    python -m experiments.cscn.nesting

The log odds of a possible team of order m increase by delta_m if it lies inside a present team of a higher order
(`coauthor_fit`, methods `nesting` and `nesting-degree`). Reads these fits and the output of `communities C` and writes
  nesting.csv              one row per fit and order: the possible teams inside a present team of a higher order (`sets`), the present
                           ones among them (`inside`), their expected number in the SCALE fit to the same data without the effect
                           (`without`), and delta
  nesting-loss.csv         held-out loss by split, method and order, as in `coauthor_fit`
  nesting-communities.csv  communities of the fit with the smallest objective from the three starts, for two sets of seeds, and the
                           adjusted Rand index with the reported partition
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.cscn import graphs
from experiments.cscn.communities import RESOLUTION, SHARE, consensus, links, ordered
from scale.likelihood import INNER, scores
from scale.nested import inside, member

SPLITS = (4101, 4103, 4104, 4105, 4106)


def load(data, method, start=0):
    f = np.load(graphs.OUT / f"coauthor-{data}-{method}-{start}-4.npz")
    return f["theta"], dict(zip(f["keys"].tolist(), f["beta"])), json.loads(str(f["info"]))


def main():
    source = graphs.source("C")
    best = min(range(3), key=lambda s: load("full", "nesting", s)[2]["penalized"])
    reported = np.load(graphs.OUT / "communities-C.npz")
    fits = [(k, m, 0) for k in SPLITS for m in ("nesting", "nesting-degree")] + [("full", "nesting", s) for s in range(3)]
    rows, loss = [], []
    for data, method, start in fits:
        observed = source.observed if data == "full" else graphs.split("C", data)[1].observed
        nested = inside(observed)
        _, _, info = load(data, method, start)
        plain = dict(nesting="scale", **{"nesting-degree": "degree"})[method]
        theta, beta, _ = load(data, plain, int(str(reported["best"])[5:]) if data == "full" else 0)
        for m, E in nested.items():
            p = 1 / (1 + np.exp(-beta[m] - scores(theta, E, INNER)))
            rows.append(
                dict(data=data, method=method, start=start, order=m, present=len(observed[m]), sets=len(E))
                | dict(inside=int(member(observed[m], E).sum()), without=p.sum(), delta=info["delta"][str(m)])
                | {k: info[k] for k in ("seconds", "iterations", "converged")}
                | dict(objective=info["penalized"])
            )
        if data != "full":
            d = pd.read_csv(graphs.OUT / f"coauthor-{data}-{method}-0-4.csv")
            d.insert(0, "method", method)
            d.insert(0, "split", data)
            loss.append(d[[c for c in d if not c.endswith("_expected")]])
    pd.DataFrame(rows).to_csv(graphs.OUT / "nesting.csv", index=False)
    pd.concat(loss).to_csv(graphs.OUT / "nesting-loss.csv", index=False)

    active, known = reported["active"], reported[f"{reported['best']}_0"]
    size = np.bincount(known)[1:]
    shown = active & (known <= (size >= SHARE * active.sum()).sum())
    weights, rows = links(source, load("full", "nesting", best)[0][:, 1:]), []
    for block in (0, 1):
        q = ordered(consensus(weights, block, 60, RESOLUTION["C"])[0], active)
        size = np.bincount(q)[1:]
        row = dict(start=best, block=block, communities=int((size >= SHARE * active.sum()).sum()))
        rows.append(
            row
            | dict(
                covered=int(size[: row["communities"]].sum()),
                ari_active=adjusted_rand_score(q[active], known[active]),
                ari_shown=adjusted_rand_score(q[shown], known[shown]),
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(graphs.OUT / "nesting-communities.csv", index=False)


if __name__ == "__main__":
    main()
