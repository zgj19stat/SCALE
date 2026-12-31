"""Recovery under the inner-product model: Table 1, the tables by budget ratio and at n = 200, and their macros."""
from common import (GAP, WIDER, always, column, error, error_se, panel, read, row, scientific, seconds, select,
                    summary, two, write)

FULL = (("rrmse", error, error_se), ("rrmse_9", error, error_se), ("position_rmse", error, error_se),
        ("seconds", seconds, two))
ERRORS = ("rrmse", "rrmse_9", "position_rmse")
LABEL = dict(scale="SCALE", orderwise="Order-by-order", orderwise_pairs="Order-by-order, all pairs", uniform="Uniform",
             full="Full likelihood")


def cells(data, rows, columns, groups=None):
    """One list of cells per column."""
    return [column(*summary(data, rows, name), form, form_error, groups) for name, form, form_error in columns]


def main_table(data):
    settings = (("regular", "$n=10^4$, regular dyadic participation", 100),
                ("weak", "$n=10^4$, weak dyadic participation", 100),
                ("large", "$n=10^5$, regular dyadic participation", 20))
    fits = (("scale", "SCALE"), ("orderwise4", "Order-by-order"), ("uniform4", "Uniform"))
    rows = [dict(setting=s, fit=f) for s, _, _ in settings for f, _ in fits]
    body = cells(data, rows, FULL, [r["setting"] for r in rows])
    lines = []
    for i, (setting, title, graphs) in enumerate(settings):
        lines += ([GAP] if i else []) + [panel(title, 5)]
        for j, (fit, label) in enumerate(fits):
            lines.append(row(label, *(c[3 * i + j] for c in body)))
            if j:
                always(data, dict(setting=setting, fit="scale"), dict(setting=setting, fit=fit), ERRORS, graphs)
    write("joint-recovery", "tab:all-orders",
          "Joint recovery under the inner-product model for orders two through nine.",
          "Means over 100 graphs at $n=10^4$ and 20 graphs at $n=10^5$, with $\\gamma_m=4$ for the two methods that "
          "sample the likelihood. Parentheses give Monte Carlo standard errors ($10^{-3}$ units for errors, seconds "
          "for time). Bold marks the smallest mean in each column within each setting.",
          "lrrrr", row("Method", "Pooled rRMSE", "$\\mathrm{rRMSE}_9$", "Position RMSE", "Time (s)"), lines,
          place="!tbp", stretch=WIDER)


def budget_table(data):
    fits = [("scale", None)] + [(m, g) for m in ("orderwise", "orderwise_pairs") for g in (4, 16, 64)]
    fits += [("uniform", g) for g in (4, 8, 16, 32, 64, 128, 256)]
    rows = [dict(setting="regular", fit=m + str(g or "")) for m, g in fits]
    body, lines = cells(data, rows, FULL), []
    for i, ((method, gamma), r) in enumerate(zip(fits, rows)):
        lines += [GAP] if gamma == 4 else []
        lines.append(row(LABEL[method], gamma or "---", len(select(data, **r)), *(c[i] for c in body)))
        if i:
            always(data, rows[0], r, ERRORS)
    write("budgets", "tab:budgets",
          "Error and time by budget ratio at $n=10^4$ with regular dyadic participation and orders two through nine.",
          "The ratio $\\gamma_m$ applies to orders three through nine. At order two, order-by-order and uniform "
          "sampling use $\\gamma_2=4$ and the rows ``all pairs'' keep every possible hyperedge. Parentheses give "
          "Monte Carlo standard errors ($10^{-3}$ units for errors, seconds for time). Bold marks the smallest mean "
          "in each column.",
          "lrrrrrr",
          row("Method", "$\\gamma_m$", "Graphs", "Pooled rRMSE", "$\\mathrm{rRMSE}_9$", "Position RMSE", "Time (s)"),
          lines, size="\\footnotesize", sep="3pt")


def small_table(data):
    fits = [("scale", None)] + [("orderwise", g) for g in (4, 16, 64)] + [("uniform", g) for g in (4, 16, 64, 256)]
    fits += [("full", None)]
    rows = [dict(fit=m + str(g or "")) for m, g in fits]
    body = cells(data, rows, [(f"rrmse_{m}", error, error_se) for m in (2, 3, 4)] + [("seconds", seconds, two)])
    fourth = [select(data, **r).rrmse_4 for r in rows]
    body[3:3] = [column([x.median() for x in fourth]), column([x.max() for x in fourth])]
    lines = []
    for i, (method, gamma) in enumerate(fits):
        lines += [GAP] if gamma == 4 or method == "full" else []
        lines.append(row(LABEL[method], gamma or "---", *(c[i] for c in body)))
    write("full-likelihood", "tab:full-likelihood", "$\\mathrm{rRMSE}_m$ and fitting time at $n=200$.",
          "Errors use the same 100 graphs for all methods. The ratio $\\gamma_m$ applies to all three orders. The "
          "time of the full likelihood is a mean over graphs 1--10. Parentheses give Monte Carlo standard errors "
          "($10^{-3}$ units for errors, seconds for time). Bold marks the smallest value in each column.",
          "lrrrrrrr",
          " & & \\multicolumn{3}{c}{Mean $\\mathrm{rRMSE}_m$} & \\multicolumn{2}{c}{Order four} & \\\\\n"
          "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n"
          + row("Method", "$\\gamma_m$", "$m=2$", "$m=3$", "$m=4$", "Median", "Maximum", "Time (s)"),
          lines, size="\\footnotesize", sep="3pt")


def main():
    data, small = read("joint/regular", "joint/weak", "joint/large"), read("full_likelihood/records")
    main_table(data)
    budget_table(data)
    small_table(small)

    def mean(setting, fit, name="rrmse"):
        return select(data, setting=setting, fit=fit)[name].mean()

    def ratio(setting, fit, name):
        return mean(setting, fit, name) / mean(setting, "scale", name)

    full = small[(small.method == "full") & small.seconds.notna()]
    if len(full) != 10:
        raise ValueError("expected ten timed fits of the full likelihood")
    small_mean = small.groupby("fit")[["rrmse_4", "seconds"]].mean()
    introduction = {
        "S1/large/scale/minutes": f"{mean('large', 'scale', 'seconds') / 60:.1f}",
        "S1/large/uniform/minutes": f"{mean('large', 'uniform4', 'seconds') / 60:.1f}",
        "S1/large/ratio9": f"{ratio('large', 'uniform4', 'rrmse_9'):.0f}",
        "S1/large/scale/rrmse9": f"{mean('large', 'scale', 'rrmse_9'):.2f}",
        "S1/small/scale/seconds": f"{small_mean.seconds['scale']:.1f}",
        "S1/small/full/minutes": f"{full.seconds.mean() / 60:.1f}"}

    pairs = data[(data.setting == "regular") & data.graph.isin(data[data.fit == "orderwise_pairs64"].graph)]
    pairs = pairs.groupby("fit").rrmse.mean()
    a, b = (small[small.method == m].set_index("graph") for m in ("scale", "full"))
    gap = max((a[c] - b[c]).abs().max() for c in ("rrmse_2", "rrmse_3", "rrmse_4", "rrmse"))
    simulation = {
        "S4/regular/orderwise/ratio9": f"{ratio('regular', 'orderwise4', 'rrmse_9'):.1f}",
        "S4/regular/uniform/ratio2": f"{ratio('regular', 'uniform4', 'rrmse_2'):.1f}",
        "S4/regular/uniform/ratio9": f"{ratio('regular', 'uniform4', 'rrmse_9'):.0f}",
        "S4/regular/scale/error": f"{mean('regular', 'scale'):.3f}",
        "S4/regular/orderwise/error": f"{mean('regular', 'orderwise4'):.3f}",
        "S4/weak/scale/error": f"{mean('weak', 'scale'):.3f}",
        "S4/weak/orderwise/error": f"{mean('weak', 'orderwise4'):.3f}",
        "S4/budget/orderwise64/error": f"{mean('regular', 'orderwise64'):.3f}",
        "S4/budget/orderwise64/seconds": f"{mean('regular', 'orderwise64', 'seconds'):.0f}",
        "S4/budget/allpairs64/error": f"{mean('regular', 'orderwise_pairs64'):.3f}",
        "S4/budget/allpairs64/seconds": f"{mean('regular', 'orderwise_pairs64', 'seconds'):.0f}",
        "S4/budget/uniform256/ratio9": f"{ratio('regular', 'uniform256', 'rrmse_9'):.1f}",
        "S4/allpairs/hybrid": f"{pairs['orderwise_pairs64']:.3f}",
        "S4/allpairs/orderwise": f"{pairs['orderwise64']:.3f}",
        "S4/allpairs/scale": f"{pairs['scale']:.3f}",
        "S4/budget/orderwise64/gap": f"{100 * (ratio('regular', 'orderwise64', 'rrmse') - 1):.0f}",
        "S4/budget/orderwise64/ratio": f"{ratio('regular', 'orderwise64', 'seconds'):.0f}",
        "S4/small/gap": scientific(gap),
        "S4/small/timeratio": f"{round(full.seconds.mean() / small_mean.seconds['scale'], -1):.0f}",
        "S4/small/full/lo": f"{full.seconds.min():.0f}",
        "S4/small/full/hi": f"{full.seconds.max():.0f}",
        "S4/small/uniform256/error4": f"{small_mean.rrmse_4['uniform256']:.3f}",
        "S4/small/uniform256/seconds": f"{small_mean.seconds['uniform256']:.1f}",
        "S4/small/error4": f"{small_mean.rrmse_4['scale']:.3f}"}
    return introduction, simulation
