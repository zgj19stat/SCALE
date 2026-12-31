#!/bin/sh
# Builds paper/figures/motivation.pdf (Figure 1) from results/full_likelihood/records.csv.gz.
# Panel A: the counts are the binomial coefficients C(30045, m) (see cscn_counts.py); the glyphs are schematic.
# Panel B: the largest configurations that finished within the limits, from results/timing/records.csv.gz
#          (see paper/timing.py and paper/statements.py); they are typed into motivation.tex.
# Needs python with numpy and matplotlib, and xelatex with the DejaVu Sans files shipped with matplotlib.
set -e
cd "$(dirname "$0")"
python glyphs.py
python frontier.py ../../../results/full_likelihood/records.csv.gz fr.pdf
python - <<'PYTHON'
from pathlib import Path
import matplotlib
fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
Path("fontpath.tex").write_text(
    r"\setsansfont[Path={" + fonts.as_posix() +
    r"/},BoldFont=DejaVuSans-Bold.ttf,ItalicFont=DejaVuSans-Oblique.ttf,"
    r"BoldItalicFont=DejaVuSans-BoldOblique.ttf]{DejaVuSans.ttf}" + "\n")
PYTHON
xelatex -halt-on-error -interaction=nonstopmode motivation.tex >/dev/null
mv motivation.pdf ..
rm -f motivation.aux motivation.log glyphs.tex fr.pdf fontpath.tex
