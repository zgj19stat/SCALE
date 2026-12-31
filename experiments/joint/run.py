"""Joint recovery under the inner-product model with orders two through nine.

    python -m experiments.joint.run {regular,weak,large} [--graphs 1-100] [--methods scale orderwise4 ...] [--out output]

regular  n = 10^4, mean degree 12 at order two and 20 at each higher order;
weak     n = 10^4, mean degree 4 at order two;
large    n = 10^5, mean degree 12 at order two, at most 1,040 iterations of the final fit.

Methods are scale, orderwise, orderwise_pairs (every pair of vertices kept), orderwise_fixed (pilots of the pairs only), seed
and uniform. All but scale end with the budget ratio of orders three and above; order two always has ratio 4. By default
every method is fitted to the graphs reported in the article. Records go to OUT/joint/SETTING.csv.gz.
"""
from experiments.common import (DRAWS, INNER, SEED, evaluate, fit_all, fit_sampled, fit_scale, generate, parser, rows, split,
                                warm_up, write)
from scale.kernels import compile_kernels, rank_four, rank_two
from scale.likelihood import Estimate
from scale.pairs import fit_pairs

ORDERS = tuple(range(2, 10))
SETTINGS = dict(regular=dict(n=10_000, dyad=12), weak=dict(n=10_000, dyad=4), large=dict(n=100_000, dyad=12))
# Number of graphs of every method.
METHODS = dict(
    regular={"scale": 100, "orderwise4": 100, "orderwise16": 100, "orderwise64": 100, "orderwise_pairs4": 10,
             "orderwise_pairs16": 10, "orderwise_pairs64": 10, "orderwise_fixed4": 100, "seed4": 100, "uniform4": 100,
             "uniform8": 20, "uniform16": 20, "uniform32": 20, "uniform64": 20, "uniform128": 10, "uniform256": 10},
    weak={"scale": 100, "orderwise4": 100, "orderwise_fixed4": 100, "seed4": 100, "uniform4": 100},
    large={"scale": 20, "orderwise4": 20, "uniform4": 20})


def run(graph, seed, label, *, steps=520, **options):
    """One fit of the inner-product model."""
    method, gamma = split(label)
    kernel = rank_two if graph.truth.shape[1] == 3 else rank_four
    if method == "scale":
        return fit_scale(graph, seed, steps=steps, **options)
    if method == "orderwise_pairs":
        theta, beta, info = fit_pairs(graph, seed, kernel, gamma, steps=steps)
        return Estimate(theta, beta, {}, INNER), info
    return fit_sampled(graph, seed, method.removesuffix("_fixed"), gamma=gamma, gamma_dyad=4, final_steps=steps,
                       update=method != "orderwise_fixed", loss=kernel)


def main():
    p = parser(__doc__)
    p.add_argument("setting", choices=SETTINGS)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--vertices", type=int, help="another number of vertices, for a quick trial")
    a = p.parse_args()
    design, reported = SETTINGS[a.setting], METHODS[a.setting]
    compile_kernels(2)
    warm_up(run, a.methods or reported)
    for g in a.graphs:
        labels = a.methods or [label for label, last in reported.items() if g <= last]
        if not labels:
            continue
        seed = SEED + g
        graph = generate(a.vertices or design["n"], ORDERS, seed, dyad=design["dyad"])
        steps = 1040 if a.setting == "large" else 520
        estimates, details = fit_all(graph, seed, labels, lambda *x: run(*x, steps=steps, **(
            dict(certify=True) if x[2] == "scale" else {})))
        lead = dict(setting=a.setting, graph=g)
        errors = evaluate(graph, estimates, seed, DRAWS)
        write(a.out / "joint" / f"{a.setting}.csv.gz", rows(lead, graph, seed, labels, details, errors), ("graph",))


if __name__ == "__main__":
    main()
