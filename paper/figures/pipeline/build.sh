#!/bin/sh
# Builds paper/figures/pipeline.pdf (Figure 2) with xelatex.
set -e
cd "$(dirname "$0")"
python - <<'PYTHON'
from pathlib import Path
import matplotlib
fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
Path("fontpath.tex").write_text(
    r"\setsansfont[Path={" + fonts.as_posix() +
    r"/},BoldFont=DejaVuSans-Bold.ttf,ItalicFont=DejaVuSans-Oblique.ttf,"
    r"BoldItalicFont=DejaVuSans-BoldOblique.ttf]{DejaVuSans.ttf}" + "\n")
PYTHON
xelatex -halt-on-error -interaction=nonstopmode pipeline.tex >/dev/null
mv pipeline.pdf ..
rm -f pipeline.aux pipeline.log fontpath.tex
