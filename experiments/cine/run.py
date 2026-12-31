"""Comparison with CINE for orders two through five on n = 32, 64, 128, 256, 512 and 1,024 vertices.

    python -m experiments.cine.run [--sizes 32 64] [--graphs 1-100] [--methods scale cine cine_refit] [--out output]

cine           the design of CINE with enumerated seeds and pilots fitted to the pairs;
cine_refit     pilots refitted before each order m >= 4. Its seeds come from the suffix recursion instead of the enumeration,
               with the same probabilities, so only its errors are comparable;
cine_refit_cm  the same with the coefficient of the seed weight replaced by c_m (n = 512 in the article).

Hypergraphs with n <= 200 are evaluated by enumeration. For larger n, every method is evaluated in a pair with order-by-order
sampling: squared errors over the likely hyperedges of either fit are summed exactly, and 10^6 draws per order estimate the
rest (scale/census.py). The fits of CINE, and the order-by-order fits they are paired with, run L-BFGS-B in the
original coordinates (`balance_vertices=False`). This changes the path of the optimizer but not the maximizer. The saved
records of CINE were computed with NATIVE_NUMERICS=1 on processors with AVX-512, so other processors give other random draws.
The records leave out the times, which experiments/timing/run.py measures. They go to OUT/cine/records.csv.gz.
"""
from experiments.common import DRAWS, SEED, evaluate, fit_sampled, fit_scale, generate, parser, rows, write

ORDERS = (2, 3, 4, 5)
SIZES = (32, 64, 128, 256, 512, 1024)
METHODS = ("scale", "cine", "cine_refit")


def errors(graph, seed, method):
    """Details of one fit and its errors."""
    scale = method == "scale"
    estimate, details = fit_scale(graph, seed) if scale else fit_sampled(graph, seed, method, balance_vertices=False)
    fits = {method: estimate}
    if len(graph.truth) > 200:
        fits["orderwise"] = fit_sampled(graph, seed, "orderwise", balance_vertices=scale)[0]
    return details, evaluate(graph, fits, seed, DRAWS, precision=len(fits) == 2)[method]


def main():
    p = parser(__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    p.add_argument("--methods", nargs="+", default=METHODS)
    a = p.parse_args()
    for n in a.sizes:
        for g in a.graphs:
            seed = SEED + g
            graph = generate(n, ORDERS, seed)
            pairs = {method: errors(graph, seed, method) for method in a.methods}
            records = rows(dict(n=n, graph=g), graph, seed, a.methods, *({m: pair[i] for m, pair in pairs.items()}
                                                                       for i in (0, 1)))
            for record, method in zip(records, a.methods):
                record["objective"] = pairs[method][0]["objective"]
                for name in ("gamma", "seconds", "details"):
                    del record[name]
                print(n, g, method, round(record["rrmse"], 4), flush=True)
            write(a.out / "cine" / "records.csv.gz", records, ("n", "graph", "method"))


if __name__ == "__main__":
    main()
