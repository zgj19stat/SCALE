"""Regenerate every reported number, table and figure from results/.

    python paper/build.py [--check MANUSCRIPT_DIR]

Runs the summarizers below, which write paper/values/<name>.tex, paper/tables/*.tex and paper/figures/timing-order.pdf,
draws Figure 3 and merges the macro files into paper/values.tex, the file the manuscript inputs. Figures 1 and 2 are built
by paper/figures/motivation/build.sh and paper/figures/pipeline/build.sh (they need xelatex), and
paper/tables/settings.tex is written by hand.

With --check alone, verifies the generated tables and macros. With --check MANUSCRIPT_DIR, compares paper/values.tex, paper/tables/ and the figures with a copy of the manuscript sources
(a directory holding JASA_preparing/values.tex, Tables/ and Figures/) and lists every difference.
"""
import argparse
from hashlib import sha256
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARIZERS = ("implementation", "timing", "cine", "cine_refit", "degree_model", "full_likelihood", "joint", "targets", "appendix")
FIGURES = ("simulation",)  # scripts that draw a figure and define no macros
DEFINITION = re.compile(r"\\(?:expandafter\\def\\csname VSim@(?P<key>[^\\]+)\\endcsname|newcommand\{\\(?P<name>Scale\w+)\})\{(?P<value>.*)\}$")


def macros(path):
    found = {}
    for line in Path(path).read_text().splitlines():
        match = DEFINITION.match(line.strip())
        if match:
            found[match["key"] or match["name"]] = match["value"]
    return found


def merge():
    lines = [r"\providecommand{\Vsim}[1]{\csname VSim@#1\endcsname}"]
    seen = set()
    for name in SUMMARIZERS:
        for line in (ROOT / "values" / f"{name}.tex").read_text().splitlines():
            match = DEFINITION.match(line.strip())
            if not match:
                continue
            key = match["key"] or match["name"]
            if key in seen:
                sys.exit(f"macro {key} is defined twice")
            seen.add(key)
            lines.append(line.strip())
    (ROOT / "values.tex").write_text("\n".join(lines) + "\n")
    return len(seen)


def embedded_tables(supplement):
    """Match the label and complete float, including the continuation of Table D.3."""
    problems = []
    pattern = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.S)
    actual = pattern.findall(supplement)
    for name in ("timing", "local", "authors", "loss", "recovery"):
        template = (ROOT / "tables" / f"cscn-{name}.tex").read_text()
        expected = pattern.findall(template)
        if len(expected) != (2 if name == "authors" else 1):
            raise ValueError(f"unexpected number of floats for {name}")
        label = re.search(r"\\label\{[^}]+\}", expected[0])[0]
        starts = [i for i, block in enumerate(actual) if label in block]
        if len(starts) != 1:
            problems.append(f"expected one embedded {label}")
            continue
        first = starts[0]
        blocks = actual[first:first + len(expected)]
        if [t.split() for t in blocks] != [t.split() for t in expected]:
            problems.append(f"embedded table {name} differs")
    return problems


def same_figure(left, right):
    if not right.exists():
        return False
    if left.read_bytes() == right.read_bytes():
        return True
    # PDF timestamps and object numbers need not match.
    def pixels(path):
        return subprocess.run(["pdftoppm", "-r", "180", str(path)],
                              check=True, stdout=subprocess.PIPE).stdout
    a, b = pixels(left), pixels(right)
    return bool(a) and a == b


def check(manuscript):
    manuscript = Path(manuscript)
    article = "".join((manuscript / "JASA_preparing" / name).read_text()
                      for name in ("main.tex", "supplement.tex"))
    sources = article + "".join(p.read_text() for p in sorted((manuscript / "Tables").glob("*.tex")))
    used = set(re.findall(r"\\Vsim\{([^}]*)\}", sources)) | set(re.findall(r"\\(Scale[A-Za-z]+)", sources))
    ours, theirs = macros(ROOT / "values.tex"), macros(manuscript / "JASA_preparing" / "values.tex")
    problems = [f"missing macro {k}" for k in sorted(used - set(ours))]
    problems += [f"macro {k}: {ours[k]} here, {theirs.get(k)} in the manuscript"
                 for k in sorted(used & set(ours)) if ours[k] != theirs.get(k)]
    for table in sorted((manuscript / "Tables").glob("*.tex")):
        mine = ROOT / "tables" / table.name
        if not mine.exists() or mine.read_text().split() != table.read_text().split():
            problems.append(f"table {table.name} differs")
    problems += embedded_tables((manuscript / "JASA_preparing" / "supplement.tex").read_text())
    print("Checked Tables D.1 through D.5 (six floats)")
    for figure in sorted(manuscript / "Figures" / f"{Path(name).stem}.pdf"
                         for name in set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", article))):
        mine = ROOT / "figures" / figure.name
        if not mine.exists():
            problems.append(f"figure {figure.name} missing")
        elif not same_figure(mine, figure):
            problems.append(f"figure {figure.name} differs at 180 dpi")
    print(f"{len(used)} macros used by the manuscript, {len(ours)} generated")
    print("\n".join(problems) if problems else "everything matches")


    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", nargs="?", const="materials", metavar="MANUSCRIPT_DIR")
    parser.add_argument("--skip-summarizers", action="store_true")
    args = parser.parse_args()
    if not args.skip_summarizers:
        for name in SUMMARIZERS + FIGURES + ("cscn_tables", "cscn_validation"):
            subprocess.run([sys.executable, str(ROOT / f"{name}.py")], check=True)
    print(f"paper/values.tex: {merge()} macros")
    if args.check == "materials":
        for line in (ROOT/"SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"changed paper file: {name}")
        print("Generated tables and numerical macros match the packaged records")
    elif args.check:
        check(args.check)
