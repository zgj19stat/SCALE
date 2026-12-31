"""Fitting times under the inner-product model.

    python -m experiments.timing.run CONFIG [--graphs 1-5] [--methods scale orderwise4 uniform4 cine4 full] [--out output]

CONFIG is A<n>, orders two through five on n vertices (32 to 100,000 in the article), or B<M>, orders two through M (3 to 9) on
500 vertices. A fit stops after two hours or at 10 GiB of memory. In the article a method that reached a limit was not run at
larger configurations of the same series: the full likelihood was run up to A128 and B3, and CINE up to A1024 and B6. Order-by-order
sampling and uniform sampling use the compiled kernels of scale/kernels.py. Records go to OUT/timing/records.csv.gz.
"""
from experiments.common import SEED, fit_all, fit_sampled, fit_scale, generate, parser, split, warm_up, write
from experiments.timing.limits import LimitReached, limits
import json
from time import perf_counter

from scale.kernels import compile_kernels, rank_two

SECONDS, GIB = 7200, 10


def run(graph, seed, label, *, steps=520):
    method, gamma = split(label)
    if method == "scale":
        return fit_scale(graph, seed, steps=steps)
    options = {} if gamma is None else dict(gamma=gamma)
    if method in ("orderwise", "uniform"):
        options["loss"] = rank_two
    return fit_sampled(graph, seed, method, steps=steps, **options)


def limited(graph, seed, label):
    start = perf_counter()
    try:
        with limits(SECONDS, GIB):
            estimate, details = run(graph, seed, label)
        return estimate, dict(details, status="returned")
    except LimitReached as reason:
        return None, dict(seconds=perf_counter() - start, iterations=None, converged=None, status=str(reason))


def main():
    p = parser(__doc__, graphs="1-5")
    p.add_argument("config")
    p.add_argument("--methods", nargs="+", default=("scale", "orderwise4", "uniform4"))
    a = p.parse_args()
    n, highest = (int(a.config[1:]), 5) if a.config[0] == "A" else (500, int(a.config[1:]))
    compile_kernels(2)
    warm_up(run, a.methods)
    for g in a.graphs:
        seed = SEED + g
        graph = generate(n, tuple(range(2, highest + 1)), seed)
        _, details = fit_all(graph, seed, a.methods, limited)
        records = []
        for label in a.methods:
            (method, gamma), d = split(label), details[label]
            nodes = json.dumps(dict(nodes={str(m): v for m, v in d["nodes"].items()}), separators=(",", ":")) \
                if "nodes" in d else None
            records.append(dict(config=a.config, n=n, highest=highest, graph=g, seed=seed, method=method, gamma=gamma,
                                seconds=d["seconds"], iterations=d["iterations"],
                                converged=None if d["converged"] is None else int(d["converged"]), status=d["status"],
                                details=nodes))
        write(a.out / "timing" / "records.csv.gz", records, ("config", "graph", "method"))


if __name__ == "__main__":
    main()
