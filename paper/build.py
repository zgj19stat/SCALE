"""Rebuild the numbers, tables and Figure 3 of Section 4 and of the simulation supplement from results/.

    python paper/build.py [--check [MANUSCRIPT_DIR]]

Writes paper/tables/*.tex, paper/values.tex (the macros that the manuscript inputs) and paper/figures/simulation.pdf.
Figures 1 and 2 are built by paper/figures/motivation/build.sh and paper/figures/pipeline/build.sh, which need xelatex.

--check without a directory compares the rebuilt numbers and tables with paper/SHA256SUMS. --check MANUSCRIPT_DIR compares
them and the figures with the sources of the manuscript, a directory with JASA_preparing/, Tables/ and Figures/, and lists
every difference. Both also test the statements in paper/statements.py, numbers written out in the text.
"""
import argparse
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import cine
import inference
import other_models
import recovery
import robustness
import settings
import simulation
import statements
import timing

HERE = Path(__file__).resolve().parent
OWN_TABLES = ("budgets", "cine", "coverage", "degree-model", "full-likelihood", "joint-recovery", "other-models",
              "robustness", "settings", "targets", "timing", "variants")
OWN_FIGURES = ("motivation", "pipeline", "simulation")
SECTION_5 = ("coauthorship", "citations")  # figures of the data analysis, compared by paper/section5.py
DATA_MACRO, DATA_TABLE = "S5/", "cscn-"     # prefixes of its macros and tables
DEFINITION = re.compile(r"\\(?:expandafter\\def\\csname VSim@(?P<key>[^\\]+)\\endcsname|newcommand\{\\(?P<name>Scale\w+)\})"
                        r"\{(?P<value>.*)\}$")


def define(key, value):
    if key.startswith("Scale"):
        return f"\\newcommand{{\\{key}}}{{{value}}}"
    return f"\\expandafter\\def\\csname VSim@{key}\\endcsname{{{value}}}"


def build():
    """Run every summarizer and write the macros, each of which has one source."""
    introduction, simulations = recovery.main()
    parts = [(None, settings.main()), ("Section 1", introduction), ("Section 4", simulations)]
    for module in (other_models, robustness, timing, inference, cine):
        new = module.main()
        if set(new) & set(simulations):
            raise ValueError(f"{module.__name__} repeats a macro")
        simulations |= new
    lines = ["\\providecommand{\\Vsim}[1]{\\csname VSim@#1\\endcsname}"]
    for title, values in parts:
        lines += ([f"% {title}"] if title else []) + [define(k, v) for k, v in values.items()]
    (HERE / "values.tex").write_text("\n".join(lines) + "\n")
    simulation.main(HERE / "figures" / "simulation.pdf")
    return sum(len(values) for _, values in parts)


def macros(path):
    found = {}
    for line in Path(path).read_text().splitlines():
        if match := DEFINITION.match(line.strip()):
            found[match["key"] or match["name"]] = match["value"]
    return found


def same_figure(left, right):
    """Equal files, or equal pixels at 180 dpi since times and object numbers of a PDF need not match."""
    if left.read_bytes() == right.read_bytes():
        return True
    a, b = (subprocess.run(["pdftoppm", "-r", "180", str(p)], check=True, stdout=subprocess.PIPE).stdout
            for p in (left, right))
    return bool(a) and a == b


def compare(manuscript):
    """Differences from the manuscript outside Section 5."""
    folder = Path(manuscript)
    article = "".join((folder / "JASA_preparing" / f"{name}.tex").read_text() for name in ("main", "supplement"))
    inputs = {name for name in re.findall(r"\\input\{\.\./Tables/([^}]*)\}", article) if not name.startswith(DATA_TABLE)}
    sources = article + "".join((folder / "Tables" / f"{name}.tex").read_text() for name in sorted(inputs))
    used = set(re.findall(r"\\Vsim\{([^}]*)\}", sources)) | set(re.findall(r"\\(Scale[A-Z][A-Za-z]*)", sources))
    used = {key for key in used if not key.startswith(DATA_MACRO)}
    ours, theirs = macros(HERE / "values.tex"), macros(folder / "JASA_preparing" / "values.tex")
    problems = [f"macro {k} has no source here" for k in sorted(used - set(ours))]
    problems += [f"macro {k}: {ours[k]} here, {theirs.get(k)} in the manuscript"
                 for k in sorted(used & set(ours)) if ours[k] != theirs.get(k)]
    problems += [f"macro {k} is not used" for k in sorted(set(ours) - used)]
    problems += [f"table {name} is not input by the manuscript" for name in sorted(set(OWN_TABLES) - inputs)]
    problems += [f"table {name} has no source here" for name in sorted(inputs - set(OWN_TABLES))]
    for name in sorted(inputs & set(OWN_TABLES)):
        if (HERE / "tables" / f"{name}.tex").read_text() != (folder / "Tables" / f"{name}.tex").read_text():
            problems.append(f"table {name} differs")
    graphics = {Path(x).stem for x in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", article)}
    for name in sorted(graphics - set(SECTION_5)):
        if name not in OWN_FIGURES:
            problems.append(f"figure {name} has no source here")
        elif not same_figure(HERE / "figures" / f"{name}.pdf", folder / "Figures" / f"{name}.pdf"):
            problems.append(f"figure {name} differs at 180 dpi")
    problems += statements.missing(article)
    simulated = {key: value for key, value in theirs.items() if not key.startswith(DATA_MACRO)}
    print(f"{len(used)} macros, {len(inputs)} tables, {len(graphics - set(SECTION_5))} figures and "
          f"{len(statements.STATEMENTS)} statements outside Section 5; the macros of values.tex "
          f"{'equal' if simulated == ours else 'differ from'} those of the manuscript")
    return problems


def changed():
    """Files that differ from the packaged ones."""
    problems = []
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256((HERE / name).read_bytes()).hexdigest() != digest:
            problems.append(f"changed paper file {name}")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", nargs="?", const="", metavar="MANUSCRIPT_DIR")
    args = parser.parse_args()
    print(f"paper/values.tex: {build()} macros")
    found = statements.main()
    if args.check is not None:
        found += compare(args.check) if args.check else changed()
        print("\n".join(found) if found else "everything matches")
    if found:
        sys.exit(1)
