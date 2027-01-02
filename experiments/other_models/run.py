"""The five other occurrence models at n = 10^4: errors and fitting times, and the effect of thinning.

    python -m experiments.other_models.run {distance,directed,two_part,hyperbolic,triadic} [--thinning]
        [--graphs 1-100] [--methods scale orderwise4 ...] [--out output]

The undirected models use orders two through five and the directed model tail and head sizes one through three. The penalty on
the positions is (1/2) sum_i ||z_i||^2 for every fit. Methods are

scale               Algorithm 1, for the models with a product form (distance, directed, two_part);
difference          difference sampling, for hyperbolic and triadic;
difference_offsets  the likelihood with offsets on the draws of difference sampling;
working             the inner-product model fitted by SCALE alone;
orderwise, orderwise_unthinned, uniform, ipw   the sampled likelihoods.

The number at the end of a method is its budget ratio. By default every method is fitted to the graphs reported in the article.
Records go to OUT/other_models/MODEL.csv.gz. `--thinning` compares order-by-order sampling with and without thinning
(distance, hyperbolic and triadic) and writes OUT/other_models/thinning.csv.gz with the thinning constants and the ratios of the
raw to the nominal budgets.
"""
from experiments.common import (DRAWS, INNER, SEED, evaluate, fit_all, fit_sampled, fit_scale, generate, parser,
                                rows, split, warm_up, write)
from dataclasses import replace
from itertools import product

from scale.difference import fit_difference
from scale.kernels import compile_kernels, fast_loss
from scale.likelihood import DISTANCE, HYPERBOLIC, TRIADIC, layer_loss

ORDERS = (2, 3, 4, 5)
SIZES = tuple(product((1, 2, 3), repeat=2))
MODELS = dict(distance=dict(target=DISTANCE), directed=dict(directed=True), two_part=dict(weighted=True),
              hyperbolic=dict(target=HYPERBOLIC), triadic=dict(target=TRIADIC))
PRODUCT_FORM = ("distance", "directed", "two_part")
PRODUCT = {"scale": 100, "orderwise4": 100, "uniform4": 100, "ipw4": 20}
SAMPLED = {"difference4": 100, "difference16": 10, "difference_offsets4": 100, "difference_offsets16": 10, "working": 100,
           "orderwise4": 100, "orderwise16": 10, "uniform4": 100, "uniform16": 10, "ipw4": 20}
METHODS = dict(distance=PRODUCT, directed=PRODUCT, two_part=PRODUCT,
               hyperbolic=SAMPLED | {"difference64": 10, "ipw16": 10}, triadic=SAMPLED)
THINNING = {"orderwise4": 20, "orderwise_unthinned4": 20}
RIDGE = 1.


def run(graph, seed, label, *, steps=520, **options):
    method, gamma = split(label)
    if method == "scale":
        return fit_scale(graph, seed, steps=steps, ridge=RIDGE, **options)
    if method == "working":
        return fit_scale(replace(graph, target=INNER), seed, steps=steps, ridge=RIDGE)
    if method == "difference_offsets":
        return fit_difference(graph, seed, gamma, ridge=RIDGE, offsets=steps)
    if method == "difference":
        return fit_difference(graph, seed, gamma, ridge=RIDGE, **(dict(start=3, inner=3) if steps < 100 else {}))
    return fit_sampled(graph, seed, method.removesuffix("_unthinned"), gamma=gamma, ridge=RIDGE, final_steps=steps,
                       apply_thinning=method != "orderwise_unthinned",
                       loss=fast_loss if graph.target in (INNER, DISTANCE) else layer_loss)


def main():
    p = parser(__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--thinning", action="store_true")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--vertices", type=int, default=10_000, help="another number of vertices, for a quick trial")
    a = p.parse_args()
    design = MODELS[a.model]
    if a.thinning and a.model not in ("distance", "hyperbolic", "triadic"):
        p.error("the proposal of this model is not thinned")
    reported = THINNING if a.thinning else METHODS[a.model]
    for target, weighted in product((INNER, DISTANCE), (False, True)) if a.model in PRODUCT_FORM else ():
        compile_kernels(target=target, weighted=weighted)
    warm_up(run, a.methods or reported, orders=((1, 1), (1, 2), (2, 2)) if a.model == "directed" else ORDERS, **design)
    for g in a.graphs:
        labels = a.methods or [label for label, last in reported.items() if g <= last]
        if not labels:
            continue
        seed = SEED + g
        graph = generate(a.vertices, SIZES if a.model == "directed" else ORDERS, seed, **design)
        estimates, details = fit_all(graph, seed, labels, lambda *x: run(*x, **(
            dict(certify=True) if x[2] == "scale" else {})))
        errors = evaluate(graph, estimates, seed, DRAWS)
        records = rows(dict(model=a.model, graph=g), graph, seed, labels, details, errors)
        if a.thinning:
            for record, label in zip(records, labels):
                counts = details[label]["counts"]
                record.update({f"log_C_{m}": counts[str(m)]["log_C_m"] for m in (3, 4, 5)})
                record.update({f"draw_ratio_{m}": counts[str(m)]["B_m_raw_over_B_m"] for m in (3, 4, 5)})
        write(a.out / "other_models" / f"{'thinning' if a.thinning else a.model}.csv.gz", records, ("model", "graph"))
        if a.model == "directed":
            row = dict(graph=g, seed=seed, observed_edges=sum(map(len, graph.observed.values())), n=a.vertices)
            row.update({f"intercept_{t}_{h}": graph.beta[t, h] for t, h in SIZES})
            write(a.out / "other_models" / "directed_graphs.csv.gz", [row], ("graph",))


if __name__ == "__main__":
    main()
