"""Numbers and comparisons written out in the text of Sections 1, 2 and 4 and of the simulation supplement.

STATEMENTS maps a phrase of the manuscript to the check that supports it. `main` runs every check on the records and `missing`
looks for the phrases in the sources of the manuscript. Phrases of tables and macros are not repeated here.
"""
from itertools import product
import json
from math import comb, pi
import sys

import numpy as np
import pandas as pd

from common import RESULTS, ROOT, always, read, select, wins

sys.path.insert(0, str(ROOT / "paper" / "figures" / "motivation"))
from cscn_counts import DATA, counts  # noqa: E402

UNDIRECTED = ("distance", "hyperbolic", "triadic", "two_part")
STATEMENTS = []


def statement(*phrases):
    def add(check):
        STATEMENTS.append((phrases, check))
        return check
    return add


def close(found, stated, digits):
    """The stated number is the found one rounded to the stated number of digits after the point."""
    return round(float(found), digits) == stated


def between(values, low, high, digits):
    """The stated range is the rounded range of the values."""
    return close(min(values), low, digits) and close(max(values), high, digits)


def frame(name):
    return pd.read_csv(RESULTS / name)


def details(data, name):
    return data.details.map(lambda text: json.loads(text)[name])


def everything():
    """All records of the fits by Algorithm 1."""
    names = [f"joint/{s}" for s in ("regular", "weak", "large")] + ["full_likelihood/records", "timing/records", "cine/records"]
    names += [f"other_models/{s}" for s in ("distance", "directed", "two_part")] + [f"robustness/{s}" for s in
                                                                                  ("rank4", "sd0", "sd1")]
    return pd.concat([select(read(name), method="scale") for name in names] + [read("coverage/replications")])


# ---------------------------------------------------------------- Sections 1 and 2
@statement("30{,}045", "only 112 of", "$1.65\\times10^{38}$", "from 1 to 97 authors",
           "78\\% of the 4,546 authors with at least five papers", "appear in hyperedges of three or more orders",
           "$4.16\\times10^{40}$ ordered pairs of disjoint teams, almost all of them absent")
def network():
    c = counts()
    return (c["authors"] == 30045 and c["present"][10] == 112 and close(c["possible"][10] / 1e38, 1.65, 2)
            and (c["smallest_team"], c["largest_team"]) == (1, 97)
            and c["productive_authors"] == 4546
            and close(100 * c["share_three_orders"], 78, 0)
            and close(c["possible_directed"] / 1e40, 4.16, 2) and c["directed"] < 1e-30 * c["possible_directed"])


@statement("within two hours only up to $n=128$", "within two hours only up to $n=1{,}024$", "about 33 times as many possible",
           "exceeded two hours at highest order six", "CINE exceeded two hours at order six")
def limits():
    data = read("timing/records")
    done = data[data.status == "returned"]
    a, b = (done[done.config.str.startswith(s)] for s in "AB")
    largest = {m: (d.n.max(), select(b, method=m).highest.max()) for m, d in a.groupby("method")}
    stopped = data[data.status != "returned"]
    ratio = sum(comb(256, m) for m in range(2, 6)) / sum(comb(128, m) for m in range(2, 6))
    return (largest == {"full": (128, 4), "cine": (1024, 5), "scale": (100000, 9), "orderwise": (100000, 9),
                        "uniform": (100000, 9)}
            and set(zip(stopped.method, stopped.config)) == {("cine", "B6"), ("full", "B4")}
            and (stopped.seconds >= 7200).all()
            and close(ratio, 33, 0))


@statement("$\\upsilon_h$ is only $6.2\\times10^{-4}$", "$89\\le|\\mathcal K_{m,1}|\\le161$", "about $6\\times10^8$ multiplications",
           "$2.75\\times10^{39}$", "takes about thirty orders of magnitude fewer multiplications")
def nodes():
    h, t, r, n = 1.5, 4.5, 2, 10**5
    grid = np.array(list(product(range(-20, 21), repeat=r)))
    square = (grid**2).sum(1)
    leak = np.exp(-2 * pi**2 * square[square > 0] / h**2).sum()
    size = {m: int((h * np.sqrt(square) <= (r * comb(m, 2))**-.25 * m * 2 + t).sum()) for m in range(2, 10)}
    return (close(leak * 1e4, 6.2, 1) and (min(size.values()), max(size.values())) == (89, 161)
            and close(sum(m * k * n for m, k in size.items()) / 1e8, 6, 0)
            and close(sum(comb(n, m) for m in range(2, 10)) / 1e39, 2.75, 2)
            and close(np.log10(sum(comb(n, m) for m in range(2, 10)) / sum(m * k * n for m, k in size.items())), 31, 0))


# ---------------------------------------------------------------- Section 4
@statement("it stayed near one second up to $n=1{,}024$", "SCALE averaged less than two seconds for every highest order from three to nine",
           "Uniform sampling with $\\gamma_m=4$ was the fastest method at every size",
           "SCALE was faster than order-by-order sampling from $n=4{,}096$ on")
def times():
    data = read("timing/records")
    data["series"] = data.config.str[0]
    mean = data.groupby(["series", "n", "highest", "method"]).seconds.mean()
    a, b = (mean[s].unstack() for s in "AB")
    n = a.index.get_level_values("n")
    return ((pd.concat([a, b]).idxmin(axis=1) == "uniform").all() and ((a.scale < a.orderwise) == (n >= 4096)).all()
            and a.scale[n <= 1024].between(.5, 1.5).all() and (b.scale <= 2).all())


@statement("uniform sampling was faster only at its smallest budgets, and larger ones did not close the gap in error",
           "and still gave twice its order-nine error", "Order-by-order sampling was slower and less accurate than SCALE at every budget",
           "SCALE had smaller pooled, order-nine and position errors than every sampled likelihood on every graph",
           "but took about 16 times as long")
def budgets():
    data = read("joint/regular")
    mean = data.groupby("fit")[["seconds", "rrmse_9"]].mean()
    sampled = [f for f in mean.index if f.startswith(("orderwise", "uniform")) and "fixed" not in f]
    for fit in sampled:
        always(data, dict(fit="scale"), dict(fit=fit), ("rrmse", "rrmse_9", "position_rmse"))
    faster = {f for f in sampled if mean.seconds[f] < mean.seconds["scale"]}
    return (len(sampled) == 13 and "uniform4" in faster and faster <= {"uniform4", "uniform8"}
            and mean.rrmse_9["uniform256"] / mean.rrmse_9["scale"] >= 1.95
            and close(mean.seconds["orderwise_pairs64"] / mean.seconds["scale"], 16, 0))


@statement("its pooled error rose by almost a fifth, whereas that of SCALE, which fits all orders at once, hardly changed")
def weak_participation():
    regular, weak = (read(f"joint/{s}").groupby("fit").rrmse.mean() for s in ("regular", "weak"))
    ratio = weak / regular
    return 1.17 < ratio["orderwise4"] < 1.2 and ratio["scale"] < 1.04


@statement("With $\\gamma_m=64$, order-by-order sampling took twice as long as SCALE and was still less accurate")
def four_dimensions():
    data = read("robustness/rank4")
    always(data, dict(fit="scale"), dict(fit="orderwise64"))
    seconds = data.groupby("fit").seconds.mean()
    return close(seconds["orderwise64"] / seconds["scale"], 2, 0)


@statement("the working model alone was fitted fastest", "the additional seconds cut the error of uniform sampling to about a quarter",
           "IPW failed in four of the five models, with errors above $10^3$", "At equal budget ratios, difference sampling had the smaller",
           "four draws per present hyperedge lowered the median error of the working model at orders two through four",
           "With $\\gamma_m=64$, difference sampling had the smallest error at every order on all ten graphs")
def models():
    large, good = 0, True
    for model in ("distance", "directed", "two_part", "hyperbolic", "triadic"):
        data = read(f"other_models/{model}")
        time, median = data.groupby("fit").seconds.mean(), data.groupby("fit").rrmse.median()
        large += median["ipw4"] > 1e3
        if model in ("hyperbolic", "triadic"):
            good &= time.idxmin() == "working" and median["working"] > median["difference4"]
            for g in (4, 16):
                good &= median[f"difference{g}"] < median[f"difference_offsets{g}"]
        if model == "hyperbolic":
            order = data.groupby("fit")[[f"rrmse_{m}" for m in (2, 3, 4, 5)]].median()
            good &= (order.loc["difference4"] < order.loc["working"]).tolist() == [True, True, True, False]
            common = data[data.graph.isin(data[data.fit == "difference64"].graph)]
            good &= common.graph.nunique() == 10 and all(
                (common.pivot(index="graph", columns="fit", values=c).idxmin(axis=1) == "difference64").all() for c in order)
        if model == "directed":
            good &= time["scale"] > time["uniform4"] and .24 < median["scale"] / median["uniform4"] < .27
    return good and large == 4


@statement("by less than 1\\% for SCALE and by 8--12\\% for the sampled likelihoods", "SCALE also had the smallest mean of the largest error at every size",
           "whereas the draws inflated those of the sampled likelihoods, and those of uniform sampling most at every size")
def degree_model():
    data = pd.concat([read(f"degree_model/n{n}") for n in (500, 1000, 2000, 4000)])
    ratio, error = (data.groupby(["n", "method"])[c].mean().unstack() for c in ("se_ratio", "max_error"))
    sampled = 100 * (ratio[["orderwise", "uniform"]].stack() - 1)
    return (ratio.scale.between(1, 1.01).all() and between(sampled, 8, 12, 0)
            and (ratio.uniform > ratio.orderwise).all() and (error.idxmin(axis=1) == "scale").all()
            and (data.final_fallback.dropna() == 0).all() and np.isfinite(data.max_error).all())


@statement("Positions in four dimensions need more than ten times as many nodes as in two",
           "$|\\mathcal K_{m,1}|$ was between 1,404 and 1,868, compared with 100 to 166 at $r=2$", "SCALE uses at least a hundred nodes per order")
def node_numbers():
    first = [[k[0] for x in details(select(read(name), method="scale"), "nodes") for k in x.values() if k != ["exact"]]
             for name in ("robustness/rank4", "joint/regular", "timing/records")]
    four, two, study = first
    return (min(four), max(four)) == (1404, 1868) and (min(two), max(two)) == (100, 166) and np.mean(four) > 10 * np.mean(two) \
        and min(study) >= 100


# ---------------------------------------------------------------- Supplement A
@statement("a lattice rule with step 0.6 gave the sum for $r_+=r_-=1$ with a relative error of at most $5\\times10^{-4}$",
           "the 45 terms with $q_1+q_2\\le8$ gave that of the tensor interaction with a relative error of at most $2\\times10^{-6}$")
def expansions():
    c = json.loads((RESULTS / "implementation" / "checks.json").read_text())["expansions"]
    return (c["indefinite_error"] <= 5e-4 and close(c["indefinite_interaction"], 4.3, 1) and c["tensor_error"] <= 2e-6
            and -2.6 <= c["tensor_low"] and c["tensor_high"] <= 2.7 and c["tensor_terms"] == 45)


# ---------------------------------------------------------------- Supplement B
@statement("Only the fits of the hyperbolic model and those with inverse probability weights reached this limit")
def convergence():
    names = [f"joint/{s}" for s in ("regular", "weak", "large")] + ["full_likelihood/records", "timing/records"]
    names += [f"robustness/{s}" for s in ("rank4", "sd0", "sd1")]
    models = {m: read(f"other_models/{m}") for m in ("directed", *UNDIRECTED)}
    ipw = {m: select(d, method="ipw").converged for m, d in models.items()}
    sampled = [d[d.method.isin(("orderwise", "orderwise_pairs", "orderwise_fixed", "seed", "uniform"))]
               for d in [read(n) for n in names] + [d for m, d in models.items() if m != "hyperbolic"]]
    hyperbolic = models["hyperbolic"]
    hyperbolic = hyperbolic[hyperbolic.method.isin(("orderwise", "uniform", "ipw"))]
    return ((hyperbolic.converged == 0).all() and (pd.concat(sampled).converged == 1).all()
            and sum(int((c == 1).sum()) for m, c in ipw.items() if m != "distance") == 1)


# ---------------------------------------------------------------- Supplement C
@statement("Every fit by Algorithm~\\ref{M-alg:scale} in the simulations met the convergence tolerances")
def scale_converged():
    return (everything().converged == 1).all()


@statement("the fits from five random starts reached the same maximum as the reported fit",
           "differed by less than two units")
def starts():
    data = read("starts/records")
    spread = data.groupby("graph").objective.agg(lambda x: x.max() - x.min())
    error = data.groupby("graph").rrmse.agg(lambda x: x.max() - x.min())
    return data.groupby("graph").start.nunique().eq(6).all() and len(spread) == 10 and spread.max() < 2 and error.max() < 2e-4


@statement("SCALE and the full likelihood agreed to three decimals in all mean errors")
def full_likelihood():
    data = read("full_likelihood/records")
    columns = [c for c in data if c.startswith("rrmse")] + ["position_rmse"]
    mean = data.groupby("method")[columns].mean()
    return (mean.loc["scale"].round(3) == mean.loc["full"].round(3)).all()


@statement("$1/\\pi_e=8.32\\times10^{17}$, so the fit avoids large probabilities at the sampled absent hyperedges",
           "a few large fitted probabilities among the others then dominate the squared error")
def weighting():
    c = json.loads((RESULTS / "other_models" / "ipw_check.json").read_text())
    return (close(c["weight"] / 1e17, 8.32, 2) and c["mean_probability_sampled_absent"] < 1e-18
            and c["mean_probability_fresh"] > 1e-3 and c["fresh_draws"] == 100_000
            and close(c["mean_true_probability"] / 1e-19, 3.00, 2))


@statement("the pooled error increased on every graph, by two orders of magnitude under weak dyadic participation",
           "larger than that of the default on every graph, and its median time was longer as well")
def variants():
    good = True
    for setting in ("regular", "weak"):
        data = read(f"joint/{setting}")
        for fit in ("orderwise_fixed4", "seed4"):
            always(data, dict(fit="orderwise4"), dict(fit=fit), graphs=100)
        time, error = data.groupby("fit").seconds.median(), data.groupby("fit").rrmse.mean()
        good &= time["seed4"] > time["orderwise4"]
    return good and 50 < error["orderwise_fixed4"] / error["orderwise4"] < 500


@statement("It lowered the pooled error slightly for the first two and raised it for the third",
           "Even without thinning, order-by-order sampling had a larger median error for the triadic model than SCALE")
def thinning():
    data = read("other_models/thinning")
    triadic = select(read("other_models/triadic"), fit="difference4")
    unthinned = select(data, model="triadic", method="orderwise_unthinned")
    same = triadic[triadic.graph.isin(unthinned.graph)]
    if not unthinned.rrmse.median() > max(same.rrmse.median(), triadic.rrmse.median()):
        return False
    count = {m: wins(d, dict(method="orderwise"), dict(method="orderwise_unthinned")) for m, d in data.groupby("model")}
    return count == dict(distance=(14, 20), hyperbolic=(20, 20), triadic=(1, 20))


@statement("faster at $\\gamma_m\\le16$. SCALE had the smaller pooled error on every graph and at every budget",
           "the probability errors of SCALE and order-by-order sampling fell",
           "SCALE had the smallest pooled, order-nine and position errors on every graph of both panels",
           "SCALE also led in all three errors on every graph when the degree parameters were equal or had twice the standard deviation",
           "rose about sixfold in the median")
def robustness():
    rank4, sd0, sd1 = (read(f"robustness/{s}") for s in ("rank4", "sd0", "sd1"))
    for fit in set(rank4.fit) - {"scale"}:
        always(rank4, dict(fit="scale"), dict(fit=fit))
    for panel in (sd0, sd1):
        for fit in set(panel.fit) - {"scale"}:
            always(panel, dict(fit="scale"), dict(fit=fit), ("rrmse", "rrmse_9", "position_rmse"), 50)
    time = rank4.groupby("fit").seconds.mean()
    a, b = (d.groupby("fit")[["rrmse", "rrmse_9", "position_rmse"]].mean() for d in (sd0, sd1))
    middle = [d[d.fit == "uniform4"].rrmse_9.median() for d in (sd0, sd1)]
    down = all((b.loc[f, ["rrmse", "rrmse_9"]] < a.loc[f, ["rrmse", "rrmse_9"]]).all() for f in ("scale", "orderwise4"))
    return (time[["orderwise4", "orderwise16"]].max() < time["scale"] < time["orderwise64"] and down
            and close(middle[1] / middle[0], 6, 0)
            and (b.position_rmse > a.position_rmse).all())


@statement("Refitting lowered the mean errors of CINE at every size, and SCALE remained better on every graph")
def cine():
    data = read("cine/records")
    mean = data.groupby(["n", "method"])[["rrmse", "position_rmse"]].mean()
    for n in (32, 64, 128, 256, 512, 1024):
        always(select(data, n=n), dict(method="scale"), dict(method="cine_refit"), ("rrmse", "position_rmse"), 100)
    return (mean.xs("cine_refit", level="method") < mean.xs("cine", level="method")).all(axis=None)


@statement("On 16 of the fits, the step would have changed 99\\% of the coordinates by at most 0.04 standard errors")
def newton_step():
    data = frame("coverage/newton_step.csv")
    return len(data) == 16 and data["quantile99"].max() <= .04


def main():
    """Phrases whose check fails."""
    problems = []
    for phrases, check in STATEMENTS:
        try:
            supported = bool(check())
        except ValueError as reason:
            supported = False
            print(f"{check.__name__}: {reason}")
        if not supported:
            problems.append(f"statement not supported by the records ({check.__name__}): {'; '.join(phrases)}")
    return problems


def missing(article):
    """Phrases that the manuscript no longer contains."""
    article = " ".join(article.split())
    return [f"phrase not found in the manuscript ({check.__name__}): {phrase}"
            for phrases, check in STATEMENTS for phrase in phrases if phrase not in article]
