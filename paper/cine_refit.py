"""Comparison with CINE when its pilot is refitted before each order: macros CR/*, table tables/cine-refit.tex.

    python paper/cine_refit.py

Reads results/cine/refit.csv.gz and writes paper/values/cine_refit.tex and paper/tables/cine-refit.tex.
"""
import csv
import gzip
from pathlib import Path

import numpy as np
from latex import table
from cine import BOOTSTRAP_SEED, SIZES, best_flags, err, err_se, paired, ratio, se_pads

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "results" / "cine" / "refit.csv.gz"
COEFFICIENT = ROOT / "results" / "cine" / "coefficient.csv.gz"
METHODS = ("scale", "cine_refit")
OUTCOMES = (("rrmse", "Pooled rRMSE"), ("position_rmse", "Position RMSE"))


def load():
    with gzip.open(RECORDS, "rt") as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    for n in SIZES:
        for method in METHODS:
            selected = sorted((r for r in rows if int(r["n"]) == n and r["method"] == method),
                              key=lambda r: int(r["graph"]))
            assert [int(r["graph"]) for r in selected] == list(range(1, 101)), (n, method)
            data[n, method] = {key: np.array([float(r[key]) for r in selected]) for key in ("rrmse", "position_rmse", "retained")}
    return data


def coefficient_rows():
    if not COEFFICIENT.exists():
        return []
    with gzip.open(COEFFICIENT, "rt") as stream:
        return list(csv.DictReader(stream))


def main():
    data, values, rows = load(), {}, []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for n in SIZES:
        for j, (key, label) in enumerate(OUTCOMES):
            a, b = (data[n, method][key] for method in METHODS)
            for method, x in zip(METHODS, (a, b)):
                values[f"CR/n{n}/{method}/{key}"] = err(x.mean())
                values[f"CR/n{n}/{method}/{key}SE"] = err_se(x.std(ddof=1) / np.sqrt(len(x)))
            point, (low, high) = paired(a, b, rng)
            values[f"CR/n{n}/{key}"], values[f"CR/n{n}/{key}lo"], values[f"CR/n{n}/{key}hi"] = map(ratio, (point, low, high))
            rows.append((n, key, label, best_flags([a.mean(), b.mean()], err), f"{n:,}".replace(",", "{,}") if j == 0 else ""))
    # The seed coefficient of CINE replaced by c_m, everything else unchanged.
    for n in sorted({int(r["n"]) for r in coefficient_rows()}):
        records = {m: {int(r["graph"]): r for r in coefficient_rows() if int(r["n"]) == n and r["method"] == m}
                   for m in ("scale", "cine_refit_cm")}
        assert sorted(records["scale"]) == sorted(records["cine_refit_cm"]) == list(range(1, 101)), n
        x = np.array([float(records["cine_refit_cm"][g]["rrmse"]) for g in range(1, 101)])
        y = np.array([float(records["scale"][g]["rrmse"]) for g in range(1, 101)])
        assert np.allclose(y, data[n, "scale"]["rrmse"], rtol=1e-3)
        k = f"CR/n{n}/coefficient"
        values[f"{k}/rrmse"], values[f"{k}/rrmseSE"] = err(x.mean()), err_se(x.std(ddof=1) / 10)
        values[f"{k}/wins"] = str(int((y < x).sum()))
        for m, changed in (("cine_refit_cm", records["cine_refit_cm"]), ("cine_refit", None)):
            kept = np.mean([float(r["retained"]) for r in changed.values()]) if changed else data[n, m]["retained"].mean()
            values[f"{k}/retained/{m}"] = f"{round(kept, -2):,.0f}".replace(",", "{,}")
        values[f"{k}/retained/scale"] = f"{round(data[n, 'scale']['retained'].mean(), -2):,.0f}".replace(",", "{,}")
    for n in SIZES:
        values[f"CR/n{n}/wins"] = str(int((data[n, "scale"]["rrmse"] < data[n, "cine_refit"]["rrmse"]).sum()))
    pads = {}
    for method in METHODS:
        keys = [f"CR/n{n}/{method}/{key}" for n, key, *_ in rows]
        pads.update(zip(keys, se_pads([values[k + "SE"] for k in keys])))
    lines = []
    for n, key, label, flags, first in rows:
        if first and n != SIZES[0]:
            lines.append("\\addlinespace[2pt]")
        cells = []
        for method, bold in zip(METHODS, flags):
            k = f"CR/n{n}/{method}/{key}"
            mean = f"\\mathbf{{\\Vsim{{{k}}}}}" if bold else f"\\Vsim{{{k}}}"
            cells.append(f"${mean}\\,{pads[k]}(\\Vsim{{{k}SE}})$")
        lines.append(f"{first} & {label} & " + " & ".join(cells) +
                     f" & $\\Vsim{{CR/n{n}/{key}}}$ & $[\\Vsim{{CR/n{n}/{key}lo}},\\ \\Vsim{{CR/n{n}/{key}hi}}]$\\\\")
    caption = ("CINE with refitted pilots.", "We use the 100 graphs of Table~\\ref{tab:cine} at each size. Both "
               "methods ran on one computer, not the one used there. Each ratio divides the SCALE mean by the CINE mean. The 95\\% intervals use a "
               "paired bootstrap. Parentheses give Monte Carlo standard errors in units of $10^{-3}$. Bold marks the "
               "smaller mean.")
    (ROOT / "paper" / "tables" / "cine-refit.tex").write_text(table(
        "tab:cine-refit", *caption, "rlrrrr", "$n$ & Outcome & SCALE & CINE, refitted & Ratio & 95\\% interval\\\\", lines))
    (ROOT / "paper" / "values" / "cine_refit.tex").write_text(
        "% Generated by paper/cine_refit.py from results/cine. Do not edit.\n" +
        "".join(f"\\expandafter\\def\\csname VSim@{k}\\endcsname{{{v}}}\n" for k, v in sorted(values.items())))
    print(f"{len(values)} macros, tables/cine-refit.tex")


if __name__ == "__main__":
    main()
