"""Settings of the simulations and of the fits: the settings table and the setting macros of the supplement."""
import json

from common import RESULTS, integer, read, row, write

# Written as set in the code; the comment names the place.
FIT = {"ScaleStartSD": "0.55",             # scale/likelihood.py, spectral(): standard deviation of the starting positions
       "ScaleFtol": "10^{-10}",            # scale/direct.py, fit(): ftol of L-BFGS-B
       "ScaleGtol": "3\\times 10^{-6}"}    # scale/direct.py, fit(): gtol of L-BFGS-B
DESIGN = {"blocks": 16,            # evaluation batches, scale/evaluate.py
          "directed": None,        # mean intercepts of the directed graphs, results/other_models/directed_graphs.csv.gz
          "directedDegree": 5,     # mean degree of each pair of sizes, scale/generate.py
          "dyad": 12,              # mean degree at order two, scale/generate.py
          "epsilon": 0.2,          # uniform component of the proposals, scale/design.py
          "exponent": -20,         # exponent of the generalized mean, scale/hyperbolic.py
          "graphs": 100,
          "high": 5,               # orders two through five, experiments/other_models/run.py
          "higher": 20,            # mean degree at every higher order, scale/generate.py
          "hyperA": 1.5,           # disk radius arcosh{1 + U (cosh 1.5 - 1)} / 3, scale/hyperbolic.py
          "hyperB": 3,
          "logRate": 1.5,          # start of the weight intercepts, scale/weights.py
          "low": 2,
          "maxRole": 3,            # sizes of the directed model, experiments/other_models/run.py
          "maxSize": 6,
          "minRole": 1,
          "nSmall": 200,           # largest graph with enumerated errors, scale/evaluate.py
          "roleLayers": 9,
          "sd": 0.5,               # standard deviation of the degree parameters, scale/generate.py
          "weightIntercept": 0.5,  # log rate of the weights, scale/weights.py
          "weightSD": 0.3}         # standard deviation of their degree parameters, scale/generate.py
DRAWS = 1_000_000                  # evaluation draws per order, and draws for the intercepts and the coverage targets


def scientific(x):
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa}\\times 10^{{{int(exponent)}}}"


def table():
    inner, sampled = "\\eqref{M-eq:ip}", "S, O, U"
    rows = [("Time by graph size", inner, "32--$10^5$", "2--5", sampled + ", C, F", "3--5"),
            ("Time by highest order", inner, "500", "2--$M$, $M\\le9$", sampled + ", C, F", "5"),
            ("Full likelihood", inner, "200", "2--4", sampled + ", F", "100"),
            ("Budgets", inner, "$10^4$", "2--9", sampled, "10--100"),
            ("Joint recovery", inner, "$10^4$", "2--9", sampled, "100"),
            ("Joint recovery", inner, "$10^5$", "2--9", sampled, "20"),
            ("Other models", "(i), (iii)--(v)", "$10^4$", "2--5", sampled + ", IPW", "100"),
            ("Other models", "(ii)", "$10^4$", "1--3 per role", sampled + ", IPW", "100"),
            ("Variants", inner + ", (i), (iv), (v)", "$10^4$", "2--9, 2--5", "O, D", "20--100"),
            ("Dimension $r=4$", inner, "$10^4$", "2--9", sampled, "10--50"),
            ("Degree heterogeneity", inner, "$10^4$", "2--9", sampled + ", D", "100"),
            ("Comparison with CINE", inner, "32--1{,}024", "2--5", "S, C", "100"),
            ("Coverage", inner, "2{,}000, 5{,}000", "2--5", "S", "500"),
            ("Degree model", "$g_m=0$", "500--4{,}000", "2--5", sampled, "1{,}000")]
    write("settings", "tab:settings", "Simulation settings.",
          "Models (i)--(v) follow Section~\\ref{M-sec:sim-settings}. S, SCALE; O, order-by-order sampling; U, uniform "
          "sampling with offsets; IPW, uniform sampling with inverse probability weights; C, CINE; F, full likelihood; "
          "D, seed completion. The last column counts graphs per method or, for coverage and the degree model, "
          "replications. IPW and the budget ratios above four use 20 graphs or fewer for models (i)--(v).",
          "lllllr", row("Comparison", "Model", "$n$", "Orders", "Methods", "Graphs"), [row(*r) for r in rows],
          size="\\footnotesize", sep="3pt")


def main():
    table()
    checks = json.loads((RESULTS / "implementation" / "checks.json").read_text())
    out = FIT | {"ScaleTestMax": scientific(checks["enumeration_max_discrepancy"]),
                 "ScalePearson": f"{checks['pearson_statistic']:.4f}", "ScalePearsonDF": str(checks["pearson_df"]),
                 "ScaleNodeZ": f"{checks['node_max_abs_z']:.4f}",
                 "ScaleGradientError": scientific(checks["gradient_max_error"])}
    graphs = read("other_models/directed_graphs")
    for key, x in DESIGN.items():
        if key == "directed":
            for a in (1, 2, 3):
                for b in (1, 2, 3):
                    out[f"OTconfig/directed/{a}/{b}"] = f"{graphs[f'intercept_{a}_{b}'].mean():.3f}"
        else:
            out[f"OTconfig/{key}"] = str(x)
    # Percentiles of the true probabilities at which the possible hyperedges of the coverage study were selected.
    return out | {"CVdesign/lo": "5", "CVdesign/hi": "99.9", "CVdesign/candidates": integer(DRAWS),
                  "OTconfig/base": integer(DRAWS)}
