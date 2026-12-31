"""Reading of the records, number formats and the table shell shared by the summarizers."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "paper" / "tables"
WIDER = "\\renewcommand{\\arraystretch}{1.08}"


# ---------------------------------------------------------------- records
def read(*names):
    """Records of results/<name>.csv.gz with a column fit = method and budget ratio, such as scale or uniform16."""
    data = pd.concat([pd.read_csv(RESULTS / f"{name}.csv.gz") for name in names], ignore_index=True)
    if "method" in data:
        gamma = data.gamma if "gamma" in data else pd.Series(np.nan, index=data.index)
        data["fit"] = data.method + gamma.map(lambda g: "" if pd.isna(g) else str(int(g)))
    return data


def select(data, **match):
    for key, value in match.items():
        data = data[data[key] == value]
    return data


def summary(data, rows, column):
    """Means and Monte Carlo standard errors of a column for a list of selections."""
    parts = [select(data, **row)[column] for row in rows]
    return [x.mean() for x in parts], [x.sem() for x in parts]


def wins(data, better, worse, column="rrmse"):
    """Number of graphs on which the first selection has the smaller value, and the number of common graphs."""
    a, b = (select(data, **row).set_index("graph")[column] for row in (better, worse))
    common = a.index.intersection(b.index)
    return int((a[common] < b[common]).sum()), len(common)


def always(data, better, worse, columns=("rrmse",), graphs=None):
    """Require the first selection to have the smaller value on every common graph."""
    for column in columns:
        count, total = wins(data, better, worse, column)
        if count != total or not total or graphs not in (None, total):
            raise ValueError(f"{better} against {worse}: smaller {column} on {count} of {total} graphs")


# ---------------------------------------------------------------- numbers
def scientific(x, digits=1):
    exponent = int(np.floor(np.log10(abs(x))))
    mantissa = f"{x / 10.**exponent:.{digits}f}"
    if float(mantissa) >= 10:
        exponent += 1
        mantissa = f"{x / 10.**exponent:.{digits}f}"
    return f"{mantissa}\\times10^{{{exponent}}}"


def error(x):
    """Three decimals, scientific notation from 1,000 on."""
    return scientific(x) if abs(x) >= 1000 else f"{x:.3f}"


def error_se(x):
    """A standard error in units of 10^-3."""
    return scientific(1000 * x) if 1000 * x >= 1000 else f"{1000 * x:.1f}"


def seconds(x):
    return f"{x:,.2f}".replace(",", "{,}")


def two(x):
    return f"{x:.2f}"


def integer(x):
    return f"{x:,}".replace(",", "{,}")


def size(n):
    """A graph size, with a separator from 1,000 on."""
    return integer(n) if n >= 1000 else str(n)


def value(text):
    """The number a displayed value stands for."""
    return float(re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", text.replace("{,}", "")))


# ---------------------------------------------------------------- cells
def align(cells):
    """Phantom digits that align the plain numbers of a right-aligned column on the decimal point."""
    decimals = {c: len(c.split(".")[1]) if "." in c else 0 for c in cells if "times" not in c and c != "---"}
    width, out = max(decimals.values()), []
    for c in cells:
        missing = 0 if c not in decimals else width - decimals[c]
        out.append(c + (f"\\phantom{{{'' if decimals[c] else '.'}{'0' * missing}}}" if missing else ""))
    return out


def split_phantom(text):
    k = text.find("\\phantom")
    return (text, "") if k < 0 else (text[:k], text[k:])


def column(means, errors=None, form=error, form_error=error_se, groups=None):
    """Cells 'mean (standard error)'. The smallest displayed mean within each group of rows is bold."""
    text = [form(x) if np.isfinite(x) else None for x in means]
    groups = groups or [0] * len(text)
    shown = [i for i, t in enumerate(text) if t]
    aligned = dict(zip(shown, align([text[i] for i in shown])))
    best = {}
    for i in shown:
        best[groups[i]] = min(best.get(groups[i], np.inf), value(text[i]))
    brackets = [form_error(x) if np.isfinite(x) else None for x in errors] if errors is not None else []
    width = max((len(b.split(".")[0]) for b in brackets if b and "times" not in b), default=0)
    out = []
    for i, t in enumerate(text):
        if not t:
            out.append("\\multicolumn{1}{c}{---}")
            continue
        core, pad = split_phantom(aligned[i])
        cell = (f"\\mathbf{{{core}}}" if value(t) == best[groups[i]] else core) + pad
        if errors is not None:
            digits = len(brackets[i].split(".")[0])
            pad = "" if "times" in brackets[i] or digits == width else f"\\phantom{{{'0' * (width - digits)}}}"
            cell += f"\\,{pad}({brackets[i]})"
        out.append(f"${cell}$")
    return out


def row(*cells):
    return " & ".join(map(str, cells)) + "\\\\"


GAP = "\\addlinespace[3pt]"


def panel(title, columns):
    return f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\itshape {title}}}\\\\"


def write(name, label, title, note, spec, head, lines, size="\\small", sep="6pt", place="tbp", stretch=""):
    """A full-width table whose caption holds the title and the note. The list of tables shows the title only."""
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text(
        f"\\begin{{table}}[{place}]\n\\centering{size}{stretch}\\setlength{{\\tabcolsep}}{{{sep}}}\n"
        f"\\caption[{title}]{{{title} {note}}}\n\\label{{{label}}}\n"
        f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}\n\\toprule\n{head}\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
