"""Generate Tables D.4 and D.5 and the numerical checks in Supplement D.7."""
import argparse
import csv
import json
from hashlib import sha256
from math import floor, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / "results/cscn/validation"
SEEDS = (4101, 4103, 4104, 4105, 4106)
PAPER = 4201
ROLES = dict(Z="Coauthor", U="Cited", V="Citing")


def read(folder, name):
    file = folder / (name + ".csv")
    sums = dict(line.split("  ", 1)[::-1] for line in (folder/"SHA256SUMS").read_text().splitlines())
    if sha256(file.read_bytes()).hexdigest() != sums[file.name]:
        raise ValueError(f"Changed input {file.name}")
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, keys, expected):
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(result) != len(rows) or set(result) != {tuple(map(str, x)) for x in expected}:
        raise ValueError(f"Incomplete or duplicate records for {keys}")
    return result


def pooled(rows):
    lower = sum(float(r["uniform_positive"]) + float(r["uniform_lower"] or 0) for r in rows)
    upper = sum(float(r["scale_positive"]) + float(r["scale_upper"]) for r in rows)
    if not (isfinite(lower) and isfinite(upper) and upper > 0 and lower >= 0):
        raise ValueError("Invalid losses")
    return floor(100 * lower / upper) / 100


def ratios(r):
    n, eligible = int(r["queries"]), int(r["eligible"])
    if not 0 < eligible <= n:
        raise ValueError("Invalid number of eligible queries")
    rates = [float(r[key+"_hits"])/n for key in ("scale", "uniform", "frequency")]
    rates += [eligible/n, float(r["scale_wins"])/eligible, float(r["uniform_wins"])/eligible]
    if not all(0 <= v <= 1 for v in rates):
        raise ValueError("Invalid recovery rate")
    return rates


def summarize(folder):
    loss = index(read(folder, "loss-bounds"), ["seed", "order"],
                 [(s, m) for s in SEEDS for m in range(2, 11)])
    keys = [(s, r) for s in SEEDS for r in ROLES] + [(PAPER, r) for r in "UV"]
    q = index(read(folder, "completion"), ["seed", "role"], keys)
    papers = index(read(folder, "paper-split"), ["seed"], [(s,) for s in (*SEEDS, PAPER)])
    jobs = [(s, k, m) for s in (*SEEDS, PAPER) for k in ("D" if s == PAPER else "CD")
            for m in ("scale", "uniform")]
    checks = index(read(folder, "diagnostics"), ["seed", "network", "method"], jobs)
    for (s, k, method), r in checks.items():
        if not 0 <= float(r["pg"]) <= 3e-6:
            raise ValueError("Projected gradient exceeds tolerance")
        if int(r["train"]) + int(r["test"]) != {"C": 25718, "D": 173360}[k]:
            raise ValueError("Invalid graph counts")
        if k == "D" and r["test"] != papers[s,]["held_pairs"]:
            raise ValueError("Unmatched test counts")
    d4, high, gaps = [], [], []
    for s in SEEDS:
        z = [loss[str(s), str(m)] for m in range(2, 11)]
        h = z[3:]
        high.extend(h)
        for rows in (z, h):
            gaps.append(abs(sum(float(x["uniform_positive"]) for x in rows) /
                            sum(float(x["scale_positive"]) for x in rows) - 1))
        d4.append([sum(int(x["possible"]) for x in h),
                   round(sum(float(x["scale_expected"]) for x in h), 3),
                   round(sum(float(x["uniform_expected"]) for x in h)), pooled(z), pooled(h)])
    d5, winners = [], []
    for seeds, roles in ((SEEDS, "ZUV"), ([PAPER], "UV")):
        for role in roles:
            rates = [ratios(q[str(s), role]) for s in seeds]
            d5.append([round(100*mean(col), 2) for col in zip(*rates)])
            if len(seeds) > 1:
                winners.append(sum(v[4] > v[5] for v in rates))
    p = papers[str(PAPER),]
    share = mean(int(papers[str(s),]["shared_paper"])/int(papers[str(s),]["held_pairs"]) for s in SEEDS)
    weighted = [round(100*float(q[str(PAPER), r]["paper_"+m]), 2)
                for r in "UV" for m in ("scale", "uniform")]
    diagnostics = dict(
        max_positive_difference=round(100*max(gaps), 2),
        restart=round(sum(float(x["restart_expected"]) for x in high if int(x["seed"]) == SEEDS[0])),
        sampled=[sum(int(x[m+"_absent"]) for x in high)/5 for m in ("scale", "uniform")],
        frequent=[round(sum(int(x[m+"_frequent"]) for x in high)/5) for m in ("scale", "uniform")],
        pool=round(sum(int(x["candidates"]) for x in q.values())/sum(int(x["queries"]) for x in q.values())),
        matched_wins=winners, shared_paper=round(100*share, 1),
        duplicate=int(p["duplicate_pairs"]), pairs=int(p["held_pairs"]), papers=int(p["papers"]),
        paper_weighted=weighted)
    return d4, d5, diagnostics


def tables(d4, d5):
    rows = [f"{i} & {n:,} & {s:.3f} & {u:,} & {a:.2f} & {h:.2f}"+r"\\"
            for i, (n, s, u, a, h) in enumerate(d4, 1)]
    yield "loss", LOSS.replace("@ROWS@", "\n".join(rows))
    rows = []
    for i, (r, values) in enumerate(zip("ZUVUV", d5)):
        if i == 3:
            rows.append(r"\addlinespace")
        row = [{0: "Hyperedge", 3: "Paper"}.get(i, ""), ROLES[r], *[f"{v:.2f}" for v in values]]
        rows.append(" & ".join(row) + r"\\")
    yield "recovery", RECOVERY.replace("@ROWS@", "\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--dest", type=Path, default=HERE / "tables")
    parser.add_argument("--atlas", type=Path, help="Export only the manuscript's display values")
    args = parser.parse_args()
    d4, d5, checks = summarize(args.records)
    args.dest.mkdir(exist_ok=True, parents=True)
    for name, table in tables(d4, d5):
        (args.dest / f"cscn-{name}.tex").write_text(table)
    print("Minimum displayed bounds:", min(r[3] for r in d4), min(r[4] for r in d4))
    print(json.dumps(checks, indent=2))
    if args.atlas:
        keys = ("shared_paper", "duplicate", "pairs", "papers", "paper_weighted", "matched_wins")
        data = dict(loss=d4, recovery=d5, **{k: checks[k] for k in keys})
        args.atlas.write_text("window.CSCNValidation = " + json.dumps(data, indent=2) + ";\n")



LOSS = r"""\begin{table}[!htbp]\centering
\caption{Possible and expected test counts for teams of five to ten among the top 30 authors. No such team was present. The lower bounds on the ratio of Uniform to SCALE loss cover all test teams in each order range and are rounded down.}\label{tab:cs-loss}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule
 & \multicolumn{3}{c}{Teams among the 30 authors} & \multicolumn{2}{c}{Loss ratio bound}\\
\cmidrule(lr){2-4}\cmidrule(l){5-6}
Split & Possible & SCALE & Uniform & Orders 2--10 & Orders 5--10\\\midrule
@ROWS@
\bottomrule\end{tabular*}
\end{table}
"""

RECOVERY = r"""\begin{table}[!htbp]\centering
\caption{Author recovery (\%). We average over queries within splits, then over five hyperedge splits or one paper split. Top ten averages hits over tied ranks. Eligible is the share of queries with a match on positive frequency. Win rates for these queries count ties as half.}\label{tab:cs-recovery}
\small\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}\toprule
 & & \multicolumn{3}{c}{Top ten} & \multicolumn{3}{c}{Same frequency}\\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
Split by & Role & SCALE & Uniform & Frequency & Eligible & SCALE & Uniform\\\midrule
@ROWS@
\bottomrule\end{tabular*}
\end{table}
"""


if __name__ == "__main__":
    main()
