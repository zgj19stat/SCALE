# SCALE

**SCALE: Fitting Latent Space Models to Massive High-Order Hypergraphs**

Guojun Zhu, Haofei Wang and Mingyang Ren

SCALE fits occurrence models for hypergraphs, in which every set of vertices is a possible hyperedge, by sampling absent hyperedges in proportion to their working odds and correcting the likelihood with exact inclusion probabilities. This repository contains the method (`scale/`), the drivers of every simulation reported in the paper and its supplement (`experiments/`), the per-graph records of those runs (`results/`), and the scripts that turn the records into every number, table and figure of the simulation study (`paper/`). The [CSCN analysis](experiments/cscn_v2/README.md) includes the frozen registry, fitted positions and the comparisons in Section 5.

## Installation

Use Python 3.12. The requirements for the data analysis include the simulation dependencies. From the repository root on macOS or Linux, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/real_data/requirements.txt
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover tests
python data/CSCN-V2/verify.py
python verify.py
python paper/build.py --check
```

The first two figures also need XeLaTeX with TikZ and the DejaVu Sans files bundled with Matplotlib. Install Poppler for the optional PDF comparison against manuscript sources. Run each command from the repository root with the same environment. The checks read saved results without repeating long fits.

## Layout

| Path | Content |
| --- | --- |
| `scale/` | The method: models and scores (`likelihood.py`, `hyperbolic.py`, `weights.py`, `directed.py`), proposals and thinning (`design.py`, `sampling.py`, `domain.py`), the fitting algorithm (`fit.py`), the data-generating designs (`generate.py`), evaluation (`evaluate.py`, `census.py`), the one-step estimator (`onestep.py`) and the intercept preconditioner (`balanced.py`, `hyper_kernel.py`). |
| `experiments/<name>/` | One driver per experiment. Each reruns the reported design with the same graphs, seeds, settings and methods and writes one record per graph and method. |
| `results/<name>/` | The per-graph records of the reported runs (gzipped CSV). |
| `paper/` | `build.py` runs the summarizers `paper/<name>.py`, which read only `results/` and write the numeric macros `paper/values/<name>.tex` (merged into `paper/values.tex`), the tables `paper/tables/` and the figures `paper/figures/`. |
| `tests/` | Unit tests of the library and the implementation checks reported in the supplement. |

## From the paper to the code

| Paper | Driver | Records | Summarizer |
| --- | --- | --- | --- |
| Figure 1 | `paper/figures/motivation/` | `results/full_likelihood/`, `results/timing/`, CSCN counts | `paper/figures/motivation/build.sh` |
| Figure 2 | `paper/figures/pipeline/` | Schematic | `paper/figures/pipeline/build.sh` |
| Figures 4 and 5, Tables D.1–D.3 | [CSCN workflow](experiments/cscn_v2/README.md) | [CSCN analysis](results/cscn/README.md) | `paper/cscn.py`, `paper/cscn_tables.py`, `experiments/cscn_v2/postprocess.sh` |
| Section 5, Supplement D.7, Tables D.4–D.5 | [Held-out validation](experiments/cscn_v2/validation/README.md) | [Validation records](results/cscn/validation/) | `python paper/cscn_validation.py` |
| Figure 3 | `experiments/timing/`, `experiments/full_likelihood/`, `experiments/joint/` | `results/timing/`, `results/full_likelihood/`, `results/joint/` | `paper/simulation.py` |
| Figure B.1, Table B.2 (timing) | `experiments/timing/` | `results/timing/` | `paper/timing.py` |
| Table 1 | `experiments/joint/` | `results/joint/` | `paper/joint.py` |
| Table C.3 (full likelihood) | `experiments/full_likelihood/` | `results/full_likelihood/` | `paper/full_likelihood.py` |
| Table 2, Tables B.1 (thinning) and C.2 (triadic) | `experiments/targets/` | `results/targets/` | `paper/targets.py` |
| Table C.13 (comparison with CINE) | `experiments/cine/` | `results/cine/records.csv.gz` | `paper/cine.py` |
| Table C.14 (CINE with refitted pilots) | `experiments/cine/` | `results/cine/refit.csv.gz`, `results/cine/coefficient.csv.gz` | `paper/cine_refit.py` |
| Table C.9 (degree model) | `experiments/degree_model/` | `results/degree_model/` | `paper/degree_model.py` |
| Tables C.4–C.8 (coverage of the one-step intervals) | `experiments/coverage/` | `results/coverage/` | `paper/appendix.py` |
| Table C.10 (dimension four) | `experiments/rank_four/` | `results/rank_four/` | `paper/appendix.py` |
| Table C.11 (degree heterogeneity) | `experiments/degree/` | `results/degree/` | `paper/appendix.py` |
| One-step estimator | `experiments/one_step/` | `results/one_step/` | `paper/appendix.py` |
| Table C.12 (fixed and refitted pilots) | `experiments/pilots/` | `results/pilots/` | `paper/appendix.py` |
| Implementation checks | `tests/check_implementation.py` | `results/implementation/` | `paper/implementation.py` |
| Table C.1 (simulation settings) | | | `paper/tables/settings.tex` (written by hand) |

Each driver documents its design, options and output at the top of the file.

## Reproducing the paper

Regenerate the simulation macros, tables and figures from the records. For the data analysis, follow the [CSCN instructions](experiments/cscn_v2/README.md).

```bash
PYTHONPATH=. python paper/build.py
```

```bash
sh paper/figures/motivation/build.sh
```

```bash
sh paper/figures/pipeline/build.sh
```

Rerun an experiment, here one graph of the joint-recovery design:

```bash
PYTHONPATH=. python experiments/joint/run.py regular --graphs 1 --out ../joint.csv.gz
```

Run the tests:

```bash
PYTHONPATH=. python -m unittest discover tests
```

Every fit runs on one thread, and the drivers fix the random streams by graph number and stage, so a graph can be rerun on its own. Floating-point differences and stopping decisions can change individual fits. Use the supplied records for the reported errors. Fitting times depend on the host. The timing study and the comparison with CINE in `results/cine/records.csv.gz` ran on an Apple M1 laptop; on other processors the last bits of the generated graphs differ and the fits differ in about the sixth significant digit. The other experiments ran on Linux hosts with one numerical thread per fit.

For a comparison against the manuscript, run `python paper/build.py --check "$MANUSCRIPT_DIR"` with the folder containing `JASA_preparing`, `Tables` and `Figures`. It compares every numerical macro the paper uses, the separate tables, the five embedded tables in Supplement D including both parts of Table D.3, and all included figures. PDF files that differ in bytes must render identically at 180 dpi. Without manuscript sources, `--check` verifies the regenerated numerical files against `paper/SHA256SUMS`.

To replay the information column of Table C.9 without fitting the last order or overwriting any record, use the command below. The program searches all possible hyperedges by bounding the minimum over subsets with a supporting plane. The uniform component enters the Poisson intensity before conversion to inclusion probabilities. To check one replication add `--stop 1`. The archived Uniform records use the rare-event approximation. Its difference from the exact fraction is below 0.000000001 at every size and leaves the displayed values unchanged.

```sh
for n in 500 1000 2000 4000; do
    python -m experiments.degree_model.recompute "$n" > "../fractions-$n.csv"
done
```

Run `python -m experiments.targets.ipw_check` to reproduce the directed inverse-probability check in Supplement C. It checks the weights and the loss against direct summation, then compares the sampled absent teams to a fresh uniform draw. See `results/targets/ipw-directed.csv`.

## Data

The [Cross-Statistics Citation Network (CSCN V2)](data/CSCN-V2/README.md) was frozen on 29 December 2026 with 30,045 author records and 43,950 papers. The registry is selective. Team sizes count authors linked to a paper. The coverage tables document which bylines can be compared and how many individual signatures remain unresolved. This edition revises the [original CSCN](https://github.com/zgj19stat/FOLD/tree/2c71e264ca75b8ed959039b5f687b05bf357871c/data) by Guojun Zhu, Haofei Wang and Mingyang Ren. The [data license](data/CSCN-V2/LICENSE) applies to the tables.

Explore [CSCN Atlas](https://cscn-atlas.github.io/) in English or [Chinese](https://cscn-atlas.github.io/cn/). To check the counts in Figure 1 and the introduction, run `python paper/figures/motivation/cscn_counts.py data/CSCN-V2/data`.

## Licenses and citation

The [MIT license](LICENSE) covers the original code and its documentation. The contributors license their rights in CSCN V2 and the derived data tables under [CC BY 4.0](data/CSCN-V2/LICENSE). Third-party rights remain with their holders. See the [source and attribution notes](data/CSCN-V2/SOURCES.md) before redistribution. Cite both the method and the data if you use the application.

* Guojun Zhu, Haofei Wang and Mingyang Ren. *SCALE: Fitting Latent Space Models to Massive High-Order Hypergraphs*. Code and replication materials. https://github.com/zgj19stat/SCALE
* *Cross-Statistics Citation Network (CSCN V2)*, 29 December 2026 snapshot. Revised author registry and article memberships derived from Guojun Zhu, Haofei Wang and Mingyang Ren, *Directed Hypergraphs: Tensor Representation, Embedding Modeling, and Community Detection*, [arXiv:2611.29655](https://arxiv.org/abs/2611.29655).
