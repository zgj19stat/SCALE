"""Compare the tables and figures of Section 5 and its supplement with the sources of the manuscript.

    python paper/section5.py MANUSCRIPT_DIR

The tables come from paper/cscn_tables.py and paper/cscn_validation.py and are embedded in the supplement.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build import SECTION_5, same_figure  # noqa: E402

FLOAT = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.S)
TABLES = dict(timing=1, local=1, authors=2, loss=1, recovery=1)  # floats per table, the second one a continuation


def embedded_tables(supplement):
    """Tables of paper/tables that the supplement does not contain word for word."""
    problems, actual = [], FLOAT.findall(supplement)
    for name, floats in TABLES.items():
        expected = FLOAT.findall((ROOT / "tables" / f"cscn-{name}.tex").read_text())
        if len(expected) != floats:
            raise ValueError(f"unexpected number of floats for {name}")
        label = re.search(r"\\label\{[^}]+\}", expected[0])[0]
        starts = [i for i, block in enumerate(actual) if label in block]
        if len(starts) != 1:
            problems.append(f"expected one embedded {label}")
        elif [t.split() for t in actual[starts[0]:starts[0] + floats]] != [t.split() for t in expected]:
            problems.append(f"embedded table {name} differs")
    return problems


def main(folder):
    problems = embedded_tables((folder / "JASA_preparing" / "supplement.tex").read_text())
    problems += [f"figure {name} differs at 180 dpi" for name in SECTION_5
                 if not same_figure(ROOT / "figures" / f"{name}.pdf", folder / "Figures" / f"{name}.pdf")]
    print("\n".join(problems) if problems else "everything matches")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
