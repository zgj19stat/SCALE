"""Four-dimensional positions and degree heterogeneity at n = 10^4 with orders two through nine.

    python -m experiments.robustness.run {rank4,sd0,sd1} [--graphs 1-50] [--methods scale orderwise4 ...] [--out output]

rank4  positions of dimension four, degree parameters with standard deviation 0.5;
sd0    positions of dimension two, all degree parameters zero;
sd1    positions of dimension two, degree parameters with standard deviation one.

For sd0 and sd1 every fit has the penalty (1/2) sum_i ||z_i||^2.

The mean degree is 12 at order two and 20 at each higher order. For sd0 and sd1 the errors of the probabilities come from
experiments/robustness/evaluation.py. Records go to OUT/robustness/SETTING.csv.gz.
"""
from experiments.common import DRAWS, SEED, evaluate, fit_all, generate, parser, rows, warm_up, write
from experiments.joint.run import ORDERS, run
from experiments.robustness.evaluation import denominator, numerators, pooled
from math import sqrt

from scale.kernels import compile_kernels

SETTINGS = dict(rank4=dict(rank=4, degree_sd=.5), sd0=dict(rank=2, degree_sd=0.), sd1=dict(rank=2, degree_sd=1.))
RIDGE = dict(rank4=0., sd0=1., sd1=1.)
METHODS = dict(rank4={"scale": 20, "orderwise4": 20, "orderwise16": 20, "orderwise64": 10, "uniform4": 20},
               sd0={"scale": 50, "orderwise4": 50, "seed4": 50, "uniform4": 50},
               sd1={"scale": 50, "orderwise4": 50, "seed4": 50, "uniform4": 50})


def reweighted(errors, graph, estimates, seed, setting):
    """Replace the pooled error and the errors by order with the estimates of experiments/robustness/evaluation.py."""
    first = next(iter(errors.values()))["evaluation_by_order"]
    totals = {m: first[str(m)]["denominator"]["total"] for m in ORDERS}
    if setting == "sd1":
        totals |= {m: denominator(graph.truth, graph.beta[m], seed, m) for m in (6, 7, 8, 9)}
    squares = {m: numerators(graph, estimates, seed, m) for m in ORDERS}
    return {label: dict(e, rrmse=pooled({m: squares[m][label] for m in ORDERS}, totals),
                        rrmse_by_order={str(m): sqrt(squares[m][label] / totals[m]) for m in ORDERS})
            for label, e in errors.items()}


def main():
    p = parser(__doc__)
    p.add_argument("setting", choices=SETTINGS)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--vertices", type=int, default=10_000, help="another number of vertices, for a quick trial")
    a = p.parse_args()
    design, reported = SETTINGS[a.setting], METHODS[a.setting]
    compile_kernels(design["rank"])
    warm_up(run, a.methods or reported, rank=design["rank"])
    for g in a.graphs:
        labels = a.methods or [label for label, last in reported.items() if g <= last]
        if not labels:
            continue
        seed = SEED + g
        graph = generate(a.vertices, ORDERS, seed, dyad=12, **design)
        # The first neglected term of the series is costly at rank four, so it is reported for two graphs.
        certify = a.setting != "rank4" or g <= 2
        estimates, details = fit_all(graph, seed, labels, lambda *x: run(*x, ridge=RIDGE[a.setting], **(
            dict(certify=certify) if x[2] == "scale" else {})))
        errors = evaluate(graph, estimates, seed, DRAWS)
        if a.setting != "rank4":
            errors = reweighted(errors, graph, estimates, seed, a.setting)
        lead = dict(setting=a.setting, graph=g)
        write(a.out / "robustness" / f"{a.setting}.csv.gz", rows(lead, graph, seed, labels, details, errors), ("graph",))


if __name__ == "__main__":
    main()
