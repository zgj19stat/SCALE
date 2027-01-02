"""Settings of the simulations and of the fits: the settings table and the setting macros of the supplement."""
from common import integer, row, write

# Written as set in the code; the comment names the place.
DESIGN = {"directedDegree": 5,     # mean degree of each pair of sizes, scale/generate.py
          "dyad": 12,              # mean degree at order two, scale/generate.py
          "epsilon": 0.2,          # uniform component of the proposals, scale/design.py
          "high": 5,               # orders two through five, experiments/other_models/run.py
          "higher": 20,            # mean degree at every higher order, scale/generate.py
          "hyperA": 1.5,           # disk radius arcosh{1 + U (cosh 1.5 - 1)} / 3, scale/hyperbolic.py
          "hyperB": 3,
          "low": 2,
          "maxRole": 3,            # sizes of the directed model, experiments/other_models/run.py
          "minRole": 1,
          "nSmall": 200,           # largest graph with enumerated errors, scale/evaluate.py
          "roleLayers": 9,
          "sd": 0.5,               # standard deviation of the degree parameters, scale/generate.py
          "weightIntercept": 0.5,  # log rate of the weights, scale/weights.py
          "weightSD": 0.3}         # standard deviation of their degree parameters, scale/generate.py
DRAWS = 1_000_000                  # evaluation draws per order, and draws for the intercepts and the coverage targets


def table():
    inner, sampled = "\\eqref{M-eq:ip}", "S, O, U"
    rows = [("Time by graph size", inner, "32--$10^5$", "2--5", sampled + ", C, F", "3--5"),
            ("Time by highest order", inner, "500", "2--$M$, $M\\le9$", sampled + ", C, F", "5"),
            ("Full likelihood", inner, "200", "2--4", sampled + ", F", "100"),
            ("Budgets", inner, "$10^4$", "2--9", sampled, "10--100"),
            ("Joint recovery", inner, "$10^4$", "2--9", sampled, "100"),
            ("Joint recovery", inner, "$10^5$", "2--9", sampled, "20"),
            ("Comparison with CINE", inner, "32--1{,}024", "2--5", "S, C", "100"),
            ("Dimension $r=4$", inner, "$10^4$", "2--9", sampled, "10--20"),
            ("Degree heterogeneity", inner, "$10^4$", "2--9", sampled + ", D", "50"),
            ("Other models", "Undirected", "$10^4$", "2--5", sampled + ", IPW", "100"),
            ("Other models", "Directed", "$10^4$", "1--3 per role", sampled + ", IPW", "100"),
            ("Variants", inner + ", undirected", "$10^4$", "2--9, 2--5", "O, D", "20--100"),
            ("Coverage", inner, "2{,}000, 5{,}000", "2--5", "S", "500"),
            ("Degree model", "$g_m=0$", "500--4{,}000", "2--5", sampled, "1{,}000"),
            ("Mean degree", inner, "$10^4$", "2--9", sampled + ", N", "10")]
    write("settings", "tab:settings", "Simulation settings.",
          "The undirected models are the squared-distance, two-part, hyperbolic and triadic models of "
          "Section~\\ref{M-sec:sim-settings}. The variants leave out the two-part model. S, SCALE; O, order-by-order sampling; U, uniform "
          "sampling with offsets; IPW, uniform sampling with inverse probability weights; C, CINE; F, full likelihood; "
          "D, seed completion; N, SCALE without positions. The last column counts graphs or, for coverage and the degree model, "
          "replications. IPW and, for the five other models, budget ratios above four use up to 20 graphs.",
          "lllllr", row("Comparison", "Model", "$n$", "Orders", "Methods", "Graphs"), [row(*r) for r in rows],
          size="\\footnotesize", sep="3pt")


def main():
    table()
    out = {f"OTconfig/{key}": str(x) for key, x in DESIGN.items()}
    return out | {"CVdesign/candidates": integer(DRAWS), "OTconfig/base": integer(DRAWS)}
