"""Collect the records of the CSCN fits in results/cscn.

python -m experiments.cscn.summarize [--dest results/cscn]

Reads the fits below SCALE_OUTPUT and writes
  fits.csv            one row per large fit: iterations, convergence, objective, retained possible hyperedges
  coauthor-loss.csv   held-out loss by split, method, budget ratio and order
  citation-loss.csv   held-out loss by split, method and pair of sizes
  directions.csv      held-out loss of the citation fits in the first split for different numbers of directions
  starts.csv          median position of every citation community in the fits from the three starts
  flows.csv           authors who belong to a citation community in one role only, for every partition
  nested.csv          fits to a small network and to all authors, compared on the same possible hyperedges
  small.csv           SCALE and the full likelihood on the two small networks
and copies the tables that need no further work (times, communities, layouts, labels, shared contacts, registry).
"""

import argparse, json, re, shutil
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cscn import graphs
from experiments.cscn.citation_fit import BASIS
from scale.tensor import coordinates

COPIES = (
    ["timing", "shared", "registry", "frequent"]
    + [
        f"{k}-{name}"
        for k in "CD"
        for name in (
            "authors",
            "hubs",
            "topics",
            "theme-scores",
            "theme-summary",
            "theme-titles",
        )
    ]
    + [f"communities-{k}{end}" for k in "CD" for end in ("", "-ari")]
    + [f"same-{k}{end}" for k in "CD" for end in ("", "-summary", "-fields")]
)
NAME = re.compile(r"(coauthor|citation)-(full|\d+)-(scale|uniform|orderwise|degree)-(\d+)-([\d.]+)$")


def starts(source, least=20):
    """Median positions of the communities shown, over authors with at least `least` distinct citations in the role.

    The positions of each start are rotated to those of the fit in D-authors.csv, and `agreement` is the squared
    correlation after the rotation.
    """
    d = pd.read_csv(source / "D-authors.csv")
    theta = [np.load(source / f"citation-full-scale-{s}-4.npz") for s in range(3)]
    best = min(range(3), key=lambda s: float(json.loads(str(theta[s]["info"]))["objective"]))
    often = np.concatenate([d[f"{r}_hyperedges"] >= least for r in "UV"])
    z = [f["theta"][:, 1:] for f in theta]
    rows = []
    for s in range(3):
        u, w, v = np.linalg.svd(z[s][often].T @ z[best][often])
        agreement = w.sum() ** 2 / (z[s][often] ** 2).sum() / (z[best][often] ** 2).sum()
        for r, at in zip("UV", np.split(z[s] @ u @ v, 2)):
            use = (d[f"{r}_hyperedges"] >= least) & d[f"{r}_shown"].astype(bool)
            middle = pd.DataFrame(at[use], columns=["x", "y"]).groupby(d[f"{r}_group"][use].to_numpy()).median()
            rows += [dict(start=s, agreement=agreement, group=g, x=x, y=y) for g, x, y in middle.itertuples()]
    return pd.DataFrame(rows)


def flows(source):
    """Authors shown in both roles who belong to a community in both (`same`), only when citing (`citing`) or only when cited (`cited`).

    A community of another partition with at least 1% of the active vertices takes the number of the community in D-authors.csv
    with which it shares the most vertices.
    """
    d = pd.read_csv(source / "D-authors.csv")
    shown = np.concatenate([d[f"{r}_shown"].astype(bool) for r in "UV"])
    group = np.concatenate([d[f"{r}_group"].str[1:].fillna(0).astype(int) for r in "UV"]) * shown
    partitions = np.load(source / "communities-D.npz")
    active, rows = partitions["active"].astype(bool), []
    for name in partitions.files:
        if name in ("best", "active"):
            continue
        part = pd.Series(partitions[name]).where(active)
        size = part.value_counts()
        overlap = pd.crosstab(group[shown], part[shown])
        number = overlap.idxmax().where(size.reindex(overlap.columns) >= 0.01 * active.sum(), 0)
        u, v = part.map(number).fillna(0).astype(int).to_numpy().reshape(2, -1)
        both = (u > 0) & (v > 0)
        for k in np.unique(u[both]):
            a, b = u[both] == k, v[both] == k
            rows.append(dict(partition=name, community=k, same=(a & b).sum(), citing=(b & ~a).sum(), cited=(a & ~b).sum()))
    return pd.DataFrame(rows)


def largest(f):
    """Upper bound of the odds of all possible citations at a fit: the largest odds of two authors, and for other pairs of sizes
    a bound from the largest coordinates of distinct authors."""
    u, v = np.exp(coordinates(f["theta"], BASIS)).reshape(2, -1, len(BASIS))
    a, b = (-np.sort(-x, axis=0)[:5] for x in (u, v))
    pairs = 0.0
    for i in range(0, len(u), 2000):
        o = u[i : i + 2000] @ v.T
        o[np.arange(len(o)), np.arange(i, i + len(o))] = 0
        pairs = max(pairs, o.max())
    return max(
        np.exp(c) * (pairs if i == j == 1 else (a[:i].prod(0) * b[:j].prod(0)).sum())
        for (i, j), c in zip(f["keys"], f["intercepts"])
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=graphs.ROOT / "results" / "cscn")
    dest = p.parse_args().dest
    dest.mkdir(parents=True, exist_ok=True)
    source = graphs.OUT
    fits, loss = [], dict(coauthor=[], citation=[])
    for path in sorted(source.glob("c[oi]*.npz")):
        match = NAME.match(path.stem)
        if not match:
            continue
        network, data, method, start, gamma = match.groups()
        key = dict(
            data=data,
            method=method,
            gamma=float(gamma) if method in ("uniform", "orderwise") else np.nan,
            start=int(start),
        )
        table = path.with_suffix(".csv")
        if data != "full" and not table.exists():
            continue
        file = np.load(path)
        info = json.loads(str(file["info"]))
        fits.append(
            dict(network=network)
            | key
            | dict(
                iterations=info["iterations"],
                converged=info["converged"],
                objective=info.get("penalized", info["objective"]),
                retained=info.get("retained"),
                odds_bound=largest(file) if network == "citation" else None,
            )
        )
        if data != "full":
            d = pd.read_csv(table)
            d.insert(0, "gamma", key["gamma"])
            d.insert(0, "method", method)
            d.insert(0, "split", int(data))
            loss[network].append(d[[c for c in d if not c.endswith("_expected")]])
    pd.DataFrame(fits).to_csv(dest / "fits.csv", index=False)
    for network, parts in loss.items():
        pd.concat(parts).sort_values(["method", "gamma", "split"], kind="stable").to_csv(
            dest / f"{network}-loss.csv", index=False
        )
    rows = []
    for path in sorted(source.glob("citation-4101-scale-0-4*.csv")):
        d = pd.read_csv(path)
        count = int(path.stem.split("directions")[1]) if "directions" in path.stem else len(BASIS)
        rows.append(dict(split=4101, directions=count, loss=d.loss.sum(), constant=d.constant.sum()))
    pd.DataFrame(rows).sort_values("directions").to_csv(dest / "directions.csv", index=False)
    starts(source).to_csv(dest / "starts.csv", index=False)
    flows(source).to_csv(dest / "flows.csv", index=False)
    pd.concat([pd.read_csv(f) for f in sorted(source.glob("nested-[CD]-*.csv"))]).to_csv(
        dest / "nested.csv", index=False
    )
    small = pd.concat([pd.read_csv(f) for f in sorted(source.glob("small-[CD]-*.csv"))]).drop_duplicates(
        ["network", "method", "start"], keep="last"
    )
    small.sort_values(["network", "method", "start"]).to_csv(dest / "small.csv", index=False)
    shutil.copy(source / "C-links.npz", dest / "C-links.npz")
    missing = [name for name in COPIES if not (source / f"{name}.csv").exists()]
    for name in COPIES:
        if name not in missing:
            shutil.copy(source / f"{name}.csv", dest / f"{name}.csv")
    print(len(fits), "fits", "missing:", missing)


if __name__ == "__main__":
    main()
