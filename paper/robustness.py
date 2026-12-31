"""Four-dimensional positions and degree heterogeneity: one table and its macros."""
from common import GAP, always, column, error, error_se, panel, read, row, seconds, select, summary, two, write

PANELS = (("rank4", "Four-dimensional positions ($r=4$)",
           (("scale", None), ("orderwise", 4), ("orderwise", 16), ("orderwise", 64), ("uniform", 4))),
          ("sd0", "Degree parameters all zero", (("scale", None), ("orderwise", 4), ("seed", 4), ("uniform", 4))),
          ("sd1", "Degree parameters with standard deviation one",
           (("scale", None), ("orderwise", 4), ("seed", 4), ("uniform", 4))))
LABEL = dict(scale="SCALE", orderwise="Order-by-order", seed="Seed completion", uniform="Uniform")


def main():
    data = read(*(f"robustness/{name}" for name, _, _ in PANELS))
    rows = [dict(setting=s, fit=m + str(g or "")) for s, _, fits in PANELS for m, g in fits]
    groups = [r["setting"] for r in rows]
    body = [column(*summary(data, rows, name), form, form_error, groups) for name, form, form_error in (
        ("rrmse", error, error_se), ("rrmse_9", error, error_se), ("position_rmse", error, error_se),
        ("seconds", seconds, two))]
    lines, i = [], 0
    for setting, title, fits in PANELS:
        lines += ([GAP] if i else []) + [panel(title, 7)]
        for j, (method, gamma) in enumerate(fits):
            lines.append(row(LABEL[method], gamma or "---", len(select(data, **rows[i])), *(c[i] for c in body)))
            if j:
                always(data, dict(setting=setting, fit="scale"), rows[i])
            i += 1
    write("robustness", "tab:robustness",
          "Four-dimensional positions and degree heterogeneity at $n=10^4$ with regular dyadic participation and "
          "orders two through nine.",
          "The first panel has degree parameters with standard deviation 0.5, and the other two have $r=2$. "
          "Parentheses give Monte Carlo standard errors ($10^{-3}$ units for errors, seconds for time). Bold marks "
          "the smallest mean in each column of each panel.",
          "lrrrrrr",
          row("Method", "$\\gamma_m$", "Graphs", "Pooled rRMSE", "$\\mathrm{rRMSE}_9$", "Position RMSE", "Time (s)"),
          lines, size="\\footnotesize", sep="3pt")

    def part(setting, fit):
        return select(data, setting=setting, fit=fit)

    out = {"S4/rank4/scale/seconds": f"{part('rank4', 'scale').seconds.mean():.0f}",
           "S4/rank4/orderwise/seconds": f"{part('rank4', 'orderwise4').seconds.mean():.0f}",
           "S4/rank4/ratio": f"{part('rank4', 'orderwise4').rrmse.mean() / part('rank4', 'scale').rrmse.mean():.2f}",
           "S4/rank4/median": f"{part('rank4', 'scale').seconds.median():.0f}"}
    for key, fit in (("scale", "scale"), ("orderwise", "orderwise4"), ("seed", "seed4")):
        out[f"S4/sd1/{key}/position"] = f"{part('sd1', fit).position_rmse.mean():.3f}"
    return out
