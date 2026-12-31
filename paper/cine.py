"""Comparison with CINE: one table and its macros."""
from common import always, column, read, row, select, size, summary, write

SIZES = (32, 64, 128, 256, 512, 1024)
METHODS = ("scale", "cine", "cine_refit")


def main():
    data = read("cine/records")
    rows = [dict(n=n, method=m) for n in SIZES for m in METHODS]
    if any(len(select(data, **r)) != 100 for r in rows):
        raise ValueError("expected 100 graphs per size and method")
    for r in rows:
        if r["method"] != "scale":
            always(data, r | dict(method="scale"), r, ("rrmse", "position_rmse"), 100)
    body = [column(*summary(data, rows, name), groups=[r["n"] for r in rows]) for name in ("rrmse", "position_rmse")]
    lines = [row(size(n), *(c for part in body for c in part[3 * i:3 * i + 3])) for i, n in enumerate(SIZES)]
    write("cine", "tab:cine", "Errors of SCALE and CINE for orders two through five.",
          "Means over 100 graphs at each size. CINE uses pilots fitted to the dyadic layer, and CINE, refitted, refits "
          "them before each order from four on. Parentheses give Monte Carlo standard errors in units of $10^{-3}$. "
          "Bold marks the smallest mean for each error.",
          "rrrrrrr",
          " & \\multicolumn{3}{c}{Pooled rRMSE} & \\multicolumn{3}{c}{Position RMSE}\\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
          + row("$n$", *["SCALE & CINE & CINE, refitted"] * 2), lines, size="\\footnotesize", sep="3pt")
    mean = data.groupby(["method", "n"]).rrmse.mean()
    return {"S4/cine/scale/lo": f"{mean['scale'].min():.2f}", "S4/cine/scale/hi": f"{mean['scale'].max():.2f}",
            "S4/cine/cine/lo": f"{mean['cine'].min():.2f}", "S4/cine/cine/hi": f"{mean['cine'].max():.1f}",
            "S4/cine/coefficient": f"{mean['cine_refit_cm', 512]:.3f}",
            "S4/cine/refit512": f"{mean['cine_refit', 512]:.3f}"}
