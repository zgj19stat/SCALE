"""SCALE from random starting positions, on the graphs of experiments/joint with regular dyadic participation.

    python -m experiments.starts.run [--graphs 1-10] [--random 5] [--out output]

Start 0 is the spectral starting value of every reported fit. Starts 1, 2, ... keep its degree parameters and draw all coordinates
of the positions from N(0, 0.55^2). `objective` is the negative log likelihood with the sums of the fit, in log likelihood units.
Records go to OUT/starts/records.csv.gz.
"""
from experiments.common import DRAWS, INNER, SEED, Estimate, evaluate, generate, parser, rng_for, spectral, warm_up, write
from experiments.joint.run import ORDERS, SETTINGS, run

from scale import direct


def main():
    p = parser(__doc__, graphs="1-10")
    p.add_argument("--random", type=int, default=5)
    a = p.parse_args()
    design = SETTINGS["regular"]
    n = design["n"]
    warm_up(run, ["scale"])
    for g in a.graphs:
        seed = SEED + g
        graph = generate(n, ORDERS, seed, dyad=design["dyad"])
        estimates, details = {}, {}
        for start in range(a.random + 1):
            x = spectral(n, graph.observed[2], 2, rng_for(seed, 20))
            if start:
                x[:, 1:] = rng_for(seed, 90, start).normal(0., .55, (n, 2))
            theta, beta, info = direct.fit(graph.observed, n, x)
            estimates[str(start)], details[str(start)] = Estimate(theta, beta, {}, INNER), info
        errors, count = evaluate(graph, estimates, seed, DRAWS), sum(map(len, graph.observed.values()))
        records = [dict(graph=g, seed=seed, start=int(s), objective=d["objective"] * count, rrmse=errors[s]["rrmse"],
                        rrmse_9=errors[s]["rrmse_by_order"]["9"], position_rmse=errors[s]["position_rmse"],
                        seconds=d["seconds"], iterations=d["iterations"], converged=int(d["converged"]))
                   for s, d in details.items()]
        write(a.out / "starts" / "records.csv.gz", records, ("graph",))
        print(g, [(r["start"], round(r["objective"], 2), round(r["rrmse"], 4), r["iterations"]) for r in records], flush=True)


if __name__ == "__main__":
    main()
