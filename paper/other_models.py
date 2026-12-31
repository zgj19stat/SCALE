"""The five other models: Table 2, the detailed table, the variants of order-by-order sampling, and their macros."""
import numpy as np

from common import GAP, WIDER, align, always, column, error, panel, read, row, seconds, select, wins, write

MODELS = ("distance", "directed", "two_part", "hyperbolic", "triadic")
SUMMED = MODELS[:3]  # models with a product form, fitted without sampling
HIGHEST = dict(directed="rrmse_3_3")


def fitted(model):
    """The fit reported as SCALE."""
    return "scale" if model in SUMMED else "difference4"


def main_table(data):
    fits = ((None, "SCALE"), ("working", "Working model"), ("orderwise4", "Order-by-order"), ("uniform4", "Uniform"),
            ("ipw4", "IPW"))
    lines = [[] for _ in fits]
    for model in MODELS:
        parts = [select(data, model=model, fit=fit or fitted(model)) for fit, _ in fits]
        errors, times = ([p[c].median() if len(p) else np.nan for p in parts] for c in ("rrmse", "seconds"))
        for line, *pair in zip(lines, column(errors), column(times, form=seconds)):
            line += pair
        for (fit, _), part in zip(fits[1:], parts[1:]):
            if len(part):
                always(data, dict(model=model, fit=fitted(model)), dict(model=model, fit=fit),
                       graphs=20 if fit == "ipw4" else 100)
    pair, fill = "r@{\\extracolsep{0pt}\\hspace{5pt}}r", "@{\\extracolsep{\\fill}\\hspace{2pt}}"
    heads = ("(i) Distance", "(ii) Directed", "(iii) Two-part", "(iv) Hyperbolic", "(v) Triadic")
    rules = "".join(f"\\cmidrule({'l' if i == 4 else 'lr'}){{{2 * i + 2}-{2 * i + 3}}}" for i in range(5))
    write("targets", "tab:targets",
          "Median pooled rRMSE and fitting time in seconds for five other models at $n=10^4$.",
          "SCALE uses Algorithm~\\ref{alg:scale} for models (i)--(iii) and difference sampling with $\\gamma_m=4$ for "
          "models (iv) and (v). The working model is an inner-product model fitted alone. The three sampled "
          "likelihoods use $\\gamma_m=4$. Medians over 100 graphs, or over graphs 1--20 for IPW. SCALE had the "
          "smallest error on every graph. Bold marks the smallest value in each column.",
          "l" + fill.join([pair] * 5),
          " & " + row(*(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in heads)) + f"\n{rules}\n"
          + row("Method", *["Error & Time"] * 5),
          [row(label, *line) for (_, label), line in zip(fits, lines)],
          size="\\footnotesize", sep="2pt", place="!tbp", stretch=WIDER)


def detailed_table(data):
    first = (("scale", None, "SCALE"), ("orderwise", 4, "Order-by-order"), ("uniform", 4, "Uniform"), ("ipw", 4, "IPW"))
    second = [("difference", g, "SCALE") for g in (4, 16, 64)]
    second += [("difference_offsets", g, "Same draws, offsets") for g in (4, 16)] + [("working", None, "Working model")]
    second += [(m, g, t) for m, t in (("orderwise", "Order-by-order"), ("uniform", "Uniform"), ("ipw", "IPW"))
               for g in (4, 16)]
    titles = ("(i) Squared distance", "(ii) Directed", "(iii) Two-part", "(iv) Hyperbolic", "(v) Triadic")
    rows = []
    for model in MODELS:
        for method, gamma, label in first if model in SUMMED else second:
            part = select(data, model=model, fit=method + str(gamma or ""))
            if len(part):
                position = np.nan if model == "hyperbolic" else part.position_rmse.median()
                rows.append((model, label, gamma or "---", len(part), part.rrmse.mean(), part.rrmse.sem(),
                             part.rrmse.median(), part[HIGHEST.get(model, "rrmse_5")].median(), position,
                             part.seconds.median()))
    groups = [r[0] for r in rows]
    body = [column([r[4] for r in rows], [r[5] for r in rows], groups=groups)]
    body += [column([r[k] for r in rows], groups=groups) for k in (6, 7, 8)]
    body.append(column([r[9] for r in rows], form=seconds, groups=groups))
    lines = []
    for i, r in enumerate(rows):
        if i == 0 or r[0] != rows[i - 1][0]:
            lines += ([GAP] if i else []) + [panel(titles[MODELS.index(r[0])], 8)]
        lines.append(row(*r[1:4], *(c[i] for c in body)))
    write("other-models", "tab:other-models", "Detailed results for the five other models at $n=10^4$.",
          "Pooled rRMSE with its mean and median, and medians of the error at the highest order (size pair $(3,3)$ for "
          "the directed model), of the position RMSE and of the time. ``Same draws, offsets'' maximizes the "
          "likelihood with offsets on the draws of difference sampling. The hyperbolic model has no position error, "
          "since its positions lie in the hyperbolic plane. Parentheses give Monte Carlo standard errors in units of "
          "$10^{-3}$. Bold marks the smallest value in each column for each model.",
          "lrrrrrrr",
          " & & & \\multicolumn{2}{c}{Pooled rRMSE} & Highest & Position & \\\\\n\\cmidrule(lr){4-5}\n"
          + row("Method", "$\\gamma_m$", "Graphs", "Mean", "Median", "order", "RMSE", "Time (s)"),
          lines, size="\\footnotesize", sep="3pt", place="p")


def variant_table(joint, thinning):
    """Each variant of order-by-order sampling against the default on the same graphs."""
    rows = []
    for setting, title in (("regular", "Inner product, regular"), ("weak", "Inner product, weak")):
        rows += [(title, "Fixed pilots", joint, dict(setting=setting), "orderwise_fixed4"),
                 ("", "Seed completion", joint, dict(setting=setting), "seed4")]
    for model, title in (("distance", "Squared distance"), ("hyperbolic", "Hyperbolic"), ("triadic", "Triadic")):
        rows.append((title, "No thinning", thinning, dict(model=model), "orderwise_unthinned4"))
    numbers, errors, times = [], [], []
    for _, _, data, match, fit in rows:
        variant, default = (select(data, **match, fit=f).set_index("graph") for f in (fit, "orderwise4"))
        common = variant.index.intersection(default.index)
        better, _ = wins(data, match | dict(fit=fit), match | dict(fit="orderwise4"))
        numbers.append((len(common), better))
        errors += [error(x.rrmse[common].median()) for x in (variant, default)]
        times += [seconds(x.seconds[common].median()) for x in (variant, default)]
    errors, times, lines = align(errors), align(times), []
    for i, ((title, variant, *_), (graphs, better)) in enumerate(zip(rows, numbers)):
        lines += [GAP] if i and title else []
        lines.append(row(title, variant, graphs, *(f"${x}$" for x in errors[2 * i:2 * i + 2]), better,
                         *(f"${x}$" for x in times[2 * i:2 * i + 2])))
    write("variants", "tab:variants", "Variants of order-by-order sampling at $n=10^4$ and $\\gamma_m=4$.",
          "Each variant is compared with the default procedure on the same graphs. Errors and times are medians, and "
          "the errors are pooled rRMSE. ``Better'' counts the graphs on which the variant has the smaller pooled "
          "error.",
          "llrrrrrr",
          " & & & \\multicolumn{2}{c}{Error} & & \\multicolumn{2}{c}{Time (s)}\\\\\n"
          "\\cmidrule(lr){4-5}\\cmidrule(l){7-8}\n"
          + row("Model", "Variant", "Graphs", "Variant", "Default", "Better", "Variant", "Default"),
          lines, size="\\footnotesize", sep="4pt")


def main():
    data = read(*(f"other_models/{model}" for model in MODELS))
    thinning = read("other_models/thinning")
    main_table(data)
    detailed_table(data)
    variant_table(read("joint/regular", "joint/weak"), thinning)

    def median(model, fit, name="rrmse"):
        return select(data, model=model, fit=fit)[name].median()

    out = {"S4/directed/scale/error": error(median("directed", "scale")),
           "S4/directed/scale/seconds": f"{median('directed', 'scale', 'seconds'):.1f}",
           "S4/directed/uniform/error": error(median("directed", "uniform4")),
           "S4/directed/uniform/seconds": f"{median('directed', 'uniform4', 'seconds'):.1f}"}
    for model in ("hyperbolic", "triadic"):
        for key, fit in (("scale", "difference4"), ("inner", "working"), ("orderwise", "orderwise4")):
            out[f"S4/{model}/{key}/error"] = error(median(model, fit))
    for key, fit in (("scale", "difference4"), ("orderwise", "orderwise4"), ("uniform", "uniform4")):
        out[f"S4/triadic/{key}/max"] = f"{select(data, model='triadic', fit=fit).rrmse.max():.1f}"
    for key, fit in (("inner", "working"), ("diff4", "difference4"), ("diff16", "difference16"),
                     ("diff64", "difference64")):
        out[f"S4/hyperbolic/{key}/error5"] = f"{median('hyperbolic', fit, 'rrmse_5'):.3f}"
    out["S4/triadic/unthinned/error"] = \
        f"{select(thinning, model='triadic', method='orderwise_unthinned').rrmse.median():.3f}"
    ratios = select(thinning, method="orderwise").groupby("model")[[f"draw_ratio_{m}" for m in (3, 4, 5)]].median()
    out["S4/thin/distance/lo"] = f"{ratios.loc['distance'].min():.1f}"
    for model in ("hyperbolic", "triadic"):
        out[f"S4/thin/{model}/lo"] = f"{ratios.loc[model].min():.1f}"
        out[f"S4/thin/{model}/hi"] = f"{ratios.loc[model].max():.1f}"
    return out
