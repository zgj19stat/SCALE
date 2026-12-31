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
@statement("30{,}045", "only 112 of", "$1.65\\times10^{38}$", "43,950 papers", "from 1 to 97 authors", "97.1\\%",
           "4,546 authors with at least five papers", "78\\% appear in hyperedges of three or more orders",
           "only 25,718 present hyperedges", "$4.16\\times10^{40}$ ordered pairs", "only 173,360 are present")
def network():
    c = counts()
    return (c["authors"] == 30045 and c["present"][10] == 112 and close(c["possible"][10] / 1e38, 1.65, 2)
            and c["papers"] == 43950 and (c["smallest_team"], c["largest_team"]) == (1, 97)
            and close(100 * c["share_at_most_ten"], 97.1, 1) and c["productive_authors"] == 4546
            and close(100 * c["share_three_orders"], 78, 0) and sum(c["present"].values()) == 25718
            and close(c["possible_directed"] / 1e40, 4.16, 2) and c["directed"] == 173360)


@statement("within two hours only up to $n=128$", "within two hours only up to $n=1{,}024$", "about 33 times as many possible",
           "exceeded two hours at highest order six", "CINE exceeded two hours at order six")
def limits():
    data = read("timing/records")
    done = data[data.status == "returned"]
    a, b = (done[done.config.str.startswith(s)] for s in "AB")
    largest = {m: (d.n.max(), select(b, method=m).highest.max()) for m, d in a.groupby("method")}
    stopped = data[data.status != "returned"]
    ratio = sum(comb(256, m) for m in range(2, 6)) / sum(comb(128, m) for m in range(2, 6))
    return (largest == {"full": (128, 3), "cine": (1024, 5), "scale": (100000, 9), "orderwise": (100000, 9),
                        "uniform": (100000, 9)}
            and set(zip(stopped.method, stopped.config)) == {("cine", "B6")} and (stopped.seconds >= 7200).all()
            and close(ratio, 33, 0))


@statement("$\\upsilon_h$ is only $6.2\\times10^{-4}$", "between 89 and 161 nodes", "about $6\\times10^8$ multiplications",
           "$2.75\\times10^{39}$")
def nodes():
    h, t, r, n = 1.5, 4.5, 2, 10**5
    grid = np.array(list(product(range(-20, 21), repeat=r)))
    square = (grid**2).sum(1)
    leak = np.exp(-2 * pi**2 * square[square > 0] / h**2).sum()
    size = {m: int((h * np.sqrt(square) <= (r * comb(m, 2))**-.25 * m * 2 + t).sum()) for m in range(2, 10)}
    return (close(leak * 1e4, 6.2, 1) and (min(size.values()), max(size.values())) == (89, 161)
            and close(sum(m * k * n for m, k in size.items()) / 1e8, 6, 0)
            and close(sum(comb(n, m) for m in range(2, 10)) / 1e39, 2.75, 2))


# ---------------------------------------------------------------- Section 4
@statement("The time of SCALE stayed near one second up to $n=1{,}024$", "faster up to $n=512$ and slower from $n=1{,}024$ on",
           "the time of SCALE also stayed near one second as the highest order rose from three to nine",
           "Below $n=10^3$ the sampled likelihoods were faster", "raising the highest order from three to nine")
def times():
    data = read("timing/records")
    data["series"] = data.config.str[0]
    mean = data.groupby(["series", "n", "highest", "method"]).seconds.mean()
    a = mean["A"].droplevel("highest").unstack()
    small, large = a[a.index <= 512], a[a.index >= 1024]
    near = pd.concat([a.scale[a.index <= 1024], mean["B"].xs("scale", level="method")])
    return ((small[["orderwise", "uniform"]].max(axis=1) < small.scale).all()
            and (large[["orderwise", "uniform"]].min(axis=1) > large.scale).all() and near.between(.5, 1.7).all())


@statement("SCALE was faster and more accurate than both sampled likelihoods at every budget",
           "SCALE had smaller pooled, order-nine and position errors than every sampled likelihood on every graph")
def budgets():
    data = read("joint/regular")
    mean = data.groupby("fit").seconds.mean()
    sampled = [f for f in mean.index if f.startswith(("orderwise", "uniform")) and "fixed" not in f]
    for fit in sampled:
        always(data, dict(fit="scale"), dict(fit=fit), ("rrmse", "rrmse_9", "position_rmse"))
    return len(sampled) == 13 and mean[sampled].min() > mean["scale"]


@statement("was the fastest method for models (i) and (iii)", "fitting the working model alone was faster but less accurate",
           "The error of IPW exceeded $10^3$ in four of the five models", "At equal budget ratios, difference sampling had the smaller")
def models():
    fastest, large, good = [], 0, True
    for model in ("distance", "directed", "two_part", "hyperbolic", "triadic"):
        data = read(f"other_models/{model}")
        time, median = data.groupby("fit").seconds.mean(), data.groupby("fit").rrmse.median()
        large += median["ipw4"] > 1e3
        if model in ("hyperbolic", "triadic"):
            good &= time["working"] < time["difference4"] and median["working"] > median["difference4"]
            for g in (4, 16):
                good &= median[f"difference{g}"] < median[f"difference_offsets{g}"]
        elif time.idxmin() == "scale":
            fastest.append(model)
    return good and fastest == ["distance", "two_part"] and large == 4


@statement("by less than 1\\% for SCALE and by 8--12\\% for the sampled likelihoods", "Every final fit had a finite maximizer",
           "SCALE also had the smallest mean of the largest error at every size")
def degree_model():
    data = pd.concat([read(f"degree_model/n{n}") for n in (500, 1000, 2000, 4000)])
    ratio, error = (data.groupby(["n", "method"])[c].mean().unstack() for c in ("se_ratio", "max_error"))
    sampled = 100 * (ratio[["orderwise", "uniform"]].stack() - 1)
    return (ratio.scale.between(1, 1.01).all() and between(sampled, 8, 12, 0) and (error.idxmin(axis=1) == "scale").all()
            and (data.final_fallback.dropna() == 0).all() and np.isfinite(data.max_error).all())


@statement("Positions in four dimensions need more than ten times as many nodes as in two",
           "1,347 to 1,871 nodes, compared with 100 to 166 at $r=2$", "SCALE uses at least a hundred nodes per order")
def node_numbers():
    first = [[k[0] for x in details(select(read(name), method="scale"), "nodes") for k in x.values() if k != ["exact"]]
             for name in ("robustness/rank4", "joint/regular", "timing/records")]
    four, two, study = first
    return (min(four), max(four)) == (1347, 1871) and (min(two), max(two)) == (100, 166) and np.mean(four) > 10 * np.mean(two) \
        and min(study) >= 100


# ---------------------------------------------------------------- Supplement C
@statement("Every final fit of the hyperbolic model reached the limit", "all but one of the final fits with offsets converged",
           "The IPW fits of models (ii)--(v) reached the iteration limit")
def convergence():
    names = [f"joint/{s}" for s in ("regular", "weak", "large")] + ["full_likelihood/records", "timing/records"]
    names += [f"robustness/{s}" for s in ("rank4", "sd0", "sd1")]
    models = {m: read(f"other_models/{m}") for m in ("directed", *UNDIRECTED)}
    ipw = {m: select(d, method="ipw").converged for m, d in models.items()}
    sampled = [d[d.method.isin(("orderwise", "orderwise_pairs", "orderwise_fixed", "seed", "uniform"))]
               for d in [read(n) for n in names] + [d for m, d in models.items() if m != "hyperbolic"]]
    hyperbolic = models["hyperbolic"]
    hyperbolic = hyperbolic[hyperbolic.method.isin(("orderwise", "uniform", "ipw"))]
    return ((hyperbolic.converged == 0).all() and int((pd.concat(sampled).converged == 0).sum()) == 1
            and all((c == 0).all() for m, c in ipw.items() if m != "distance"))


# ---------------------------------------------------------------- Supplement D
@statement("Every fit by Algorithm~\\ref{M-alg:scale} in the simulations met the convergence tolerances")
def scale_converged():
    return (everything().converged == 1).all()


@statement("SCALE and the full likelihood agreed to three decimals in all mean errors")
def full_likelihood():
    data = read("full_likelihood/records")
    columns = [c for c in data if c.startswith("rrmse")] + ["position_rmse"]
    mean = data.groupby("method")[columns].mean()
    return (mean.loc["scale"].round(3) == mean.loc["full"].round(3)).all()


@statement("the inverse inclusion probability was $8.32\\times10^{17}$", "was below $10^{-18}$ among sampled absent hyperedges",
           "above $10^{-3}$ on 100,000 fresh uniform draws", "the mean true probability was $3.00\\times10^{-19}$")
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


@statement("on 14 of 20 graphs for the squared-distance model and on all 20 for the hyperbolic model but raised it on 19 of 20")
def thinning():
    data = read("other_models/thinning")
    count = {m: wins(d, dict(method="orderwise"), dict(method="orderwise_unthinned")) for m, d in data.groupby("model")}
    return count == dict(distance=(14, 20), hyperbolic=(20, 20), triadic=(1, 20))


@statement("faster at $\\gamma_m\\le16$. SCALE had the smaller pooled error on every graph and at every budget",
           "the probability errors of SCALE and order-by-order sampling fell", "rose about ninefold",
           "position error was the one criterion on which SCALE was not best")
def robustness():
    rank4, sd0, sd1 = (read(f"robustness/{s}") for s in ("rank4", "sd0", "sd1"))
    for fit in set(rank4.fit) - {"scale"}:
        always(rank4, dict(fit="scale"), dict(fit=fit))
    time = rank4.groupby("fit").seconds.mean()
    a, b = (d.groupby("fit")[["rrmse", "rrmse_9", "position_rmse"]].mean() for d in (sd0, sd1))
    down = all((b.loc[f, ["rrmse", "rrmse_9"]] < a.loc[f, ["rrmse", "rrmse_9"]]).all() for f in ("scale", "orderwise4"))
    return (time[["orderwise4", "orderwise16"]].max() < time["scale"] < time["orderwise64"] and down
            and close(b.rrmse_9["uniform4"] / a.rrmse_9["uniform4"], 9, 0)
            and all((x[c].idxmin() == "scale") == (c != "position_rmse" or x is a) for x in (a, b) for c in x))


@statement("had about 15 hyperedges each, compared with 152 on average, and their true positions had mean length 1.72",
           "(1.91 to 1.96)", "(1.47 to 1.53)", "was 0.27 to 0.28 for SCALE and 0.30 to 0.31 for the two other methods")
def low_degree():
    data = frame("robustness/low_degree.csv")
    fits, others = select(data, method="scale"), data[data.method.isin(("orderwise", "seed"))]
    return (sorted(set(data.graph)) == [1, 2, 3] and close(data.degree_low.mean(), 15, 0) and close(data.degree.mean(), 152, 0)
            and close(data.true_length_low.mean(), 1.72, 2) and between(fits.length_low, 1.91, 1.96, 2)
            and between(others.length_low, 1.47, 1.53, 2) and between(fits.position_rmse_rest, .27, .28, 2)
            and between(others.position_rmse_rest, .30, .31, 2))


@statement("Refitting lowered the mean errors of CINE at every size, and SCALE remained better on every graph")
def cine():
    data = read("cine/records")
    mean = data.groupby(["n", "method"])[["rrmse", "position_rmse"]].mean()
    for n in (32, 64, 128, 256, 512, 1024):
        always(select(data, n=n), dict(method="scale"), dict(method="cine_refit"), ("rrmse", "position_rmse"), 100)
    return (mean.xs("cine_refit", level="method") < mean.xs("cine", level="method")).all(axis=None)


@statement("by at most 0.013 standard errors and 99\\% of the coordinates by at most 0.04", "The largest change, 0.83 standard errors")
def newton_step():
    data = frame("coverage/newton_step.csv")
    worst = data.loc[data.maximum.idxmax()]
    return (data.groupby("n").size().to_dict() == {2000: 12, 5000: 4} and data["median"].max() <= .013
            and data["quantile99"].max() <= .04 and close(worst.maximum, .83, 2)
            and close(worst.alpha_at_maximum, -6, 2))       # centered after the fit, so not exactly at the bound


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
