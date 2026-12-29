#!/bin/sh
# Rebuild the two maps from the released coordinates, fixed local fits and CSCN V2.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.cscn_v2.corpus
for kind in C D; do
    python -m experiments.cscn_v2.projection "$kind" --sizes
    python -m experiments.cscn_v2.projection "$kind"
    python -m experiments.cscn_v2.labels "$kind"
done
python -m experiments.cscn_v2.labels combine
python -m experiments.cscn_v2.figure
python -m experiments.cscn_v2.citation_figure
