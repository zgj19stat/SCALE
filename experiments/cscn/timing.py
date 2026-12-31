"""Times of the fits reported in the article, one fit after the other on one thread.

python -m experiments.cscn.timing [--data full 4101 4103 4104 4105 4106]

Repeats the fits of `coauthor_fit` and `citation_fit` without the held-out loss and adds a row for each to
timing.csv. The number of iterations and the objective are written with the time, so that a run can be
compared with the stored fits. Fits that timing.csv already contains are skipped.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import argparse
import csv

import numpy as np

from experiments.cscn import citation_fit, coauthor_fit, graphs
from scale import difference_tensor as T
from scale.direct import fit
from scale.kernels import compile_kernels

SPLITS = ("4101", "4103", "4104", "4105", "4106")


def load(kind, data):
    if data == "full":
        return None, graphs.source(kind), 1.0
    mask, graph, _ = graphs.split(kind, int(data))
    return mask, graph, 0.9


def coauthors(data, method, gamma, start):
    mask, graph, fraction = load("C", data)
    n = graph.n
    init = graphs.initialize(graph, graphs.START + start)
    o = graph.observed
    few = {k: np.unique(v[:40] % 60, axis=0) for k, v in o.items()}
    few = {k: np.array([e for e in v if len(set(e)) == k], np.int32) for k, v in few.items()}
    few = {k: v for k, v in few.items() if len(v)}
    compile_kernels()
    fit(
        few,
        60,
        init[:60].copy(),
        exact_limit=0,
        terms=3,
        steps=2,
        early=(1,),
        later=(1,),
        **coauthor_fit.RIDGE
    )
    coauthor_fit.fit_sampled(few, 60, init[:60].copy(), 1, 4.0, guided=True)
    if method == "scale":
        return fit(o, n, init, fraction=fraction, **coauthor_fit.RIDGE, **coauthor_fit.PLAN)[2]
    return coauthor_fit.fit_sampled(
        o, n, init, graphs.SEED, gamma, guided=method == "orderwise", mask=mask, fraction=fraction
    )[2]


def citations(data, method, gamma, start):
    mask, graph, fraction = load("D", data)
    w = np.abs(
        graphs.initialize(graph)[:, 1:]
        if not start
        else np.random.default_rng(start).normal(0.3, 0.2, (2 * graph.n, 2))
    )
    o = graph.observed
    mellin = T.Mellin()
    warm = {k: v[:50] for k, v in o.items()}
    T.fit_tensor(warm, graph.n, w, 1, 1.0, first=1, steps=1, mellin=mellin)
    citation_fit.fit_uniform(warm, graph.n, w, 1, 1.0, steps=1)
    if method == "scale":
        return T.fit_tensor(o, graph.n, w, graphs.SEED, gamma, steps=6000, mellin=mellin, fraction=fraction)[
            1
        ]
    return citation_fit.fit_uniform(o, graph.n, w, graphs.SEED, gamma, mask, fraction, 6000)[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", default=["full", *SPLITS])
    chosen = p.parse_args().data
    sampled = [("uniform", 4.0), ("uniform", 16.0), ("orderwise", 4.0), ("orderwise", 16.0), ("orderwise", 64.0)]
    plan = [(kind, "full", "scale", 4.0, start) for start in range(3) for kind in "CD"]
    plan += [("D", "full", "uniform", 4.0, 0), ("C", "full", "uniform", 4.0, 0), ("C", "full", "orderwise", 4.0, 0)]
    plan += [("C", split, *method, 0) for split in SPLITS for method in [("scale", 4.0), *sampled]]
    path = graphs.OUT / "timing.csv"
    for kind, data, method, gamma, start in plan:
        if data not in chosen:
            continue
        setting = dict(network=kind, data=data, method=method, gamma=gamma, start=start)
        if path.exists() and any(all(line[k] == str(v) for k, v in setting.items()) for line in csv.DictReader(open(path))):
            continue
        info = (coauthors if kind == "C" else citations)(data, method, gamma, start)
        iterations = sum(t["iterations"] for t in info["trace"]) if "trace" in info else info["iterations"]
        row = setting | dict(seconds=info["seconds"], iterations=iterations, objective=info["objective"])
        print(row, flush=True)
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, row)
            if new:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
