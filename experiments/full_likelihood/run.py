"""Comparison with the full likelihood at n = 200 under the inner-product model with orders two through four.

    python -m experiments.full_likelihood.run [--graphs 1-100] [--methods scale full ...] [--out output]

SCALE, order-by-order sampling, uniform sampling with offsets at several budget ratios, and the full likelihood, all with the
penalty (1/2) sum_i ||z_i||^2. The errors are exact sums over all possible hyperedges. All
likelihoods except that of SCALE use the compiled kernels of scale/kernels.py. One fit of the full likelihood takes a few
minutes. Records go to OUT/full_likelihood/records.csv.gz.
"""
from experiments.common import (DRAWS, SEED, evaluate, fit_all, fit_sampled, fit_scale, generate, parser, rows, split,
                                warm_up, write)
from scale.kernels import compile_kernels, fast_loss

N = 200
ORDERS = (2, 3, 4)
METHODS = ("scale", "orderwise4", "orderwise16", "orderwise64", "uniform4", "uniform16", "uniform64", "uniform256", "full")
RIDGE = 1.


def run(graph, seed, label, *, steps=520):
    method, gamma = split(label)
    if method == "scale":
        return fit_scale(graph, seed, steps=steps, ridge=RIDGE, certify=True, time_diagnostics=False)
    options = {} if gamma is None else dict(gamma=gamma)
    return fit_sampled(graph, seed, method, ridge=RIDGE, final_steps=steps, loss=fast_loss, **options)


def main():
    p = parser(__doc__)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--vertices", type=int, default=N, help="another number of vertices, for a quick trial")
    a = p.parse_args()
    compile_kernels()
    warm_up(run, a.methods)
    for g in a.graphs:
        seed = SEED + g
        graph = generate(a.vertices, ORDERS, seed)
        estimates, details = fit_all(graph, seed, a.methods, run)
        records = rows(dict(graph=g), graph, seed, a.methods, details, evaluate(graph, estimates, seed, DRAWS))
        write(a.out / "full_likelihood" / "records.csv.gz", records, ("graph",))


if __name__ == "__main__":
    main()
