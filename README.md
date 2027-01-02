# SCALE

**SCALE: Fitting Latent Space Models to Massive High-Order Hypergraphs**

Guojun Zhu, Haofei Wang and Mingyang Ren

An occurrence model for a hypergraph gives every set of vertices, a possible hyperedge, a probability of being present. Its log likelihood contains one term for each possible hyperedge, and hypergraphs with many vertices and high orders have far too many to list. SCALE (scalable all-order latent space estimation) computes the sum over all of them:

1. A power series of log(1 + odds) turns the sum into sums of powers of the odds. The few possible hyperedges with large odds are listed and enter exactly.
2. A Gaussian integral turns each power of the odds into an average of products with one factor per member. A lattice rule replaces the average by a weighted sum over a finite set of nodes.
3. At each node, the sum of these products over all sets of m vertices is a coefficient of a polynomial with one linear factor per vertex. A recursion computes the coefficient in time linear in the number of vertices.

SCALE maximizes the resulting likelihood over all orders jointly by L-BFGS-B, with no draws and no pilot fits. The method applies to models whose odds have a product form, among them the inner-product, squared-distance and directed inner-product models and tensor models with positive coordinates, whose odds are already a sum of products. For other models, such as hyperbolic and triadic models, SCALE sums an inner-product model fitted to the same hypergraph and estimates only the difference between the two models from draws. This step is called difference sampling.

This repository contains the method (`scale/`), the driver of every simulation in the article and its supplement (`experiments/`), the records of the reported runs (`results/`), and the scripts that rebuild the numbers, tables and figures from the records (`paper/`).

## Installation

Use Python 3.12. From the repository root on macOS or Linux, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover tests
python verify.py
python paper/build.py --check
```

The tests take one or two minutes and the other commands less than a minute. They read saved records and repeat no long fits. Run every command from the repository root with the same environment. Figures 1 and 2 also need XeLaTeX with TikZ, and the comparison with the sources of the manuscript needs Poppler.

## A first fit

```python
from scale.direct import fit
from scale.generate import generate, rng_for
from scale.likelihood import spectral

n, orders, seed = 2_000, (2, 3, 4, 5), 1
graph = generate(n, orders, seed)                     # graph.observed maps each order to an array of present hyperedges
start = spectral(n, graph.observed[2], 2, rng_for(seed, 20))
theta, beta, details = fit(graph.observed, n, start)  # degree parameters, then positions, in the columns of theta
print(details["seconds"], details["converged"])
```

The first call compiles the numerical kernels, which takes about half a minute. `fit` takes the squared-distance model with `distance=True`. If the starting value has 2n rows, for the tail and head roles, and the orders are pairs of tail and head sizes, it fits the directed model. For the hyperbolic and triadic models, use `scale.difference.fit_difference(graph, seed, gamma)` with `gamma` draws per present hyperedge.

## Layout

| Path | Content |
| --- | --- |
| `scale/direct.py` | SCALE (Algorithm 1): the series, the listed hyperedges, the intercepts and the optimizer. |
| `scale/lattice.py`, `scale/lattice_directed.py`, `scale/heavy.py` | Nodes and polynomial coefficients with their gradients, for undirected and directed models, and the search for possible hyperedges with large odds. |
| `scale/tensor.py` | SCALE for directed tensor models with positive coordinates, which can come from degree parameters and positions in the plane. |
| `scale/difference.py` | Difference sampling for the hyperbolic and triadic models. |
| `scale/information.py` | Full information of every vertex, for the Wald intervals. |
| `scale/fit.py`, `scale/pairs.py` | The methods SCALE is compared with: order-by-order sampling and its variants, uniform sampling with offsets or inverse probability weighting, CINE and the full likelihood. |
| `scale/likelihood.py`, `scale/hyperbolic.py`, `scale/weights.py`, `scale/kernels.py` | Log odds, likelihoods of listed or sampled hyperedges and starting values. `kernels.py` holds faster loops for the inner-product and squared-distance models. |
| `scale/design.py`, `scale/directed.py`, `scale/sampling.py`, `scale/domain.py` | Proposals in proportion to the odds, inclusion probabilities, thinning, uniform draws and enumeration. |
| `scale/balanced.py`, `scale/vertex_units.py`, `scale/hyper_kernel.py` | Coordinates of the optimizer scaled by the degrees or intercepts, and the loss of the hyperbolic model. |
| `scale/generate.py`, `scale/evaluate.py`, `scale/census.py` | Simulated hypergraphs, errors against the truth and coverage. |
| `experiments/<name>/` | One driver per experiment, with the design, options and output described at the top of the file. |
| `results/<name>/` | Records of the reported runs. |
| `paper/` | `build.py` and the summarizers, `values.tex` with the numbers that the manuscript inputs, `tables/` and `figures/`. |
| `tests/` | Unit tests, most of them against enumeration on small hypergraphs, and the checks of the implementation. |

## From the paper to the code

### Method and theory

| Paper | Code |
| --- | --- |
| Section 2.2: series, Gaussian integral, lattice rule, recursion, gradient, listed set | `scale/direct.py`, `scale/lattice.py`, `scale/heavy.py` |
| Section 2.3, Algorithm 1, Supplement B.1 | `scale/direct.py` |
| Section 2.3, directed model | `scale/lattice_directed.py` |
| Section 2.4, Supplement B.2: difference sampling | `scale/difference.py`, `scale/design.py` |
| Numbers of nodes and multiplications in Sections 2.2 and 2.3 | `paper/statements.py` |
| Section 3, Supplement A | Theory without code. The experiments on coverage and the degree model (Supplement C.8) illustrate Theorem 2. |
| Supplement B.3 to B.6, Algorithm B.1: order-by-order sampling, thinning, seed completion | `scale/fit.py`, `scale/design.py` |
| Checks of the implementation against enumeration | `tests/check_implementation.py`, `results/implementation/checks.json` |
| Supplement A.3: sums for interactions without nonnegative joining odds | `tests/test_expansions.py`, `results/implementation/checks.json` |

### Simulations

| Paper | Driver | Records | Summarizer |
| --- | --- | --- | --- |
| Section 1, counts of the CSCN | | `data/CSCN-V2/` | `paper/figures/motivation/cscn_counts.py` |
| Figure 1 | `experiments/timing/`, `experiments/full_likelihood/` | `results/timing/`, `results/full_likelihood/` | `paper/figures/motivation/build.sh` |
| Figure 2 | | Schematic | `paper/figures/pipeline/build.sh` |
| Figure 3 | `experiments/timing/`, `experiments/full_likelihood/`, `experiments/joint/` | `results/timing/`, `results/full_likelihood/`, `results/joint/regular.csv.gz` | `paper/simulation.py` |
| Table 1 | `experiments/joint/` | `results/joint/` | `paper/recovery.py` |
| Table 2 | `experiments/other_models/` | `results/other_models/` | `paper/other_models.py` |
| Table C.1 | | Settings of the drivers | `paper/settings.py` |
| Table C.2 | `experiments/timing/` | `results/timing/` | `paper/timing.py` |
| Supplement C.2: fits from random starts | `experiments/starts/` | `results/starts/` | `paper/statements.py` |
| Table C.3 | `experiments/full_likelihood/` | `results/full_likelihood/` | `paper/recovery.py` |
| Table C.4 | `experiments/joint/` | `results/joint/regular.csv.gz` | `paper/recovery.py` |
| Table C.5 | `experiments/cine/` | `results/cine/` | `paper/cine.py` |
| Table C.6 | `experiments/robustness/` | `results/robustness/` | `paper/robustness.py` |
| Table C.7, weighting check in Supplement C.6 | `experiments/other_models/`, `experiments/other_models/ipw_check.py` | `results/other_models/` | `paper/other_models.py` |
| Table C.8 | `experiments/joint/`, `experiments/other_models/` with `--thinning` | `results/joint/`, `results/other_models/thinning.csv.gz` | `paper/other_models.py` |
| Table C.9, Newton step in Supplement C.8 | `experiments/coverage/`, `experiments/coverage/newton_step.py` | `results/coverage/` | `paper/inference.py` |
| Table C.10 | `experiments/degree_model/` | `results/degree_model/` | `paper/inference.py` |
| Figure C.1: errors against the mean degree | `experiments/density/` | `results/density/` | `paper/density.py` |
| Numbers and comparisons written out in the text | | The records above | `paper/statements.py` |

### Data analysis

The [workflow](experiments/cscn/README.md) lists the commands in order, and [results/cscn](results/cscn/README.md) explains the records.

| Paper | Driver | Records in `results/cscn/` | Summarizer |
| --- | --- | --- | --- |
| Figures 4 and 5, Table D.5: communities, hubs, labels | `experiments/cscn/communities.py`, `maps.py`, `labels.py` | `C-*.csv`, `D-*.csv`, `communities-*.csv` | `paper/cscn_figures.py` |
| Figures 4 and 5, Table D.8: the same authors in the small and the large fits | `experiments/cscn/same.py` | `same-*.csv` | `paper/cscn.py`, `paper/cscn_figures.py` |
| Section 5 and Supplement D.5: flows between the citation roles | `experiments/cscn/communities.py`, `summarize.py` | `flows.csv` | `paper/cscn_statements.py` |
| Supplement D.1: number of directions in the tensor | `experiments/cscn/citation_fit.py` | `directions.csv` | `paper/cscn_statements.py` |
| Table D.1: starts and times | `experiments/cscn/coauthor_fit.py`, `citation_fit.py`, `timing.py` | `fits.csv`, `timing.csv` | `paper/cscn.py` |
| Table D.2: held-out losses and times | `experiments/cscn/coauthor_fit.py`, `citation_fit.py`, `timing.py` | `coauthor-loss.csv`, `citation-loss.csv`, `timing.csv` | `paper/cscn.py` |
| Table D.3: fits to different training data | `experiments/cscn/nested.py` | `nested.csv` | `paper/cscn.py` |
| Table D.4: nesting effects | `experiments/cscn/coauthor_fit.py`, `nesting.py` | `nesting*.csv` | `paper/cscn.py` |
| Table D.6: authors with high citation counts | `experiments/cscn/corpus.py` | `registry.csv` | `paper/cscn.py` |
| Table D.7: full likelihood on small networks | `experiments/cscn/small.py` | `small.csv` | `paper/cscn.py` |
| Table D.9: shared contacts | `experiments/cscn/shared.py` | `shared.csv` | `paper/cscn.py` |
| Numbers written out in the text | | The records above | `paper/cscn_statements.py` |

## Reproducing the paper

Rebuild the numbers, the tables and Figures 3 to 5 and C.1 from the records:

```sh
python paper/build.py
```

Rebuild Figures 1 and 2:

```sh
sh paper/figures/motivation/build.sh
sh paper/figures/pipeline/build.sh
```

`python paper/build.py --check` compares the rebuilt numbers and tables with `paper/SHA256SUMS` and tests the statements in `paper/statements.py` and `paper/cscn_statements.py`. With the folder that holds `JASA_preparing`, `Tables` and `Figures` as an argument, it compares the files with the sources of the manuscript instead. A figure matches if its pixels at 180 dpi are equal.

Rerun an experiment, here all methods on the first graph of Table 1:

```sh
python -m experiments.joint.run regular --graphs 1
```

New records go to `output/`, with the same columns as those in `results/`. Every driver of a simulation takes `--graphs`, for example `1-100`, and `--out`, and most take `--methods`. The saved fitting times alone add up to more than three days.

Every fit runs on one thread. The random numbers depend only on the graph and the stage of the fit, so every graph can be rerun on its own. The drivers restrict the numerical libraries to code paths that give the same results on all x86-64 processors, and the reported errors then repeat to about nine digits. The saved fits of CINE used AVX-512 code paths, as `experiments/cine/run.py` explains. Fitting times depend on the machine. All times come from cloud machines with four cores, and at most four fits ran at a time. The times of the hyperbolic and triadic models and those in `results/cine/`, `results/coverage/` and `results/degree_model/` come from an Intel Xeon with 2.10 GHz, those in `results/cscn/small.csv` from one with 2.60 GHz, and all others from one with 2.30 GHz. For the inner-product and squared-distance models, the likelihoods over listed or sampled hyperedges use the loops of `scale/kernels.py` in every experiment whose times the article compares. The times of SCALE in `results/joint/`, `results/robustness/` and `results/other_models/` include the computation of the diagnostics in `details`.

### Records

Each row describes one fit. `method` and `gamma` name the method and its budget ratio. `rrmse`, `rrmse_<order>` and `position_rmse` are the errors of Section 4.1, and `alpha_rmse` is the root mean squared error of the degree parameters. `seconds` is the fitting time, `iterations` counts the L-BFGS-B iterations of the final fit, and `converged` is 1 if it met the tolerances. `details` is a JSON object. For SCALE it holds the numbers of nodes by order and term, where a number after a plus sign counts listed hyperedges, and `neglected`, the relative size of the first neglected term of the series. The names of the methods are

| Name | Method |
| --- | --- |
| `scale` | SCALE |
| `difference` | SCALE with difference sampling |
| `difference_offsets` | Likelihood with offsets on the draws of difference sampling |
| `working` | The inner-product model alone, fitted by SCALE to data from another model |
| `orderwise` | Order-by-order sampling |
| `orderwise_pairs`, `orderwise_fixed`, `orderwise_unthinned` | The same with every pair, with fixed pilots and without thinning |
| `seed` | Seed completion |
| `uniform`, `ipw` | Uniform sampling with offsets and with inverse probability weighting |
| `cine`, `cine_refit`, `cine_refit_cm` | CINE, CINE with refitted pilots, and the latter with the coefficient c_m in the seed weight |
| `full` | Full likelihood |

## Data

The [Cross-Statistics Citation Network (CSCN V2)](data/CSCN-V2/README.md) was frozen on 29 December 2026 with 30,045 author records and 43,950 papers. The registry is selective. Team sizes count authors linked to a paper. The coverage tables document which bylines can be compared and how many individual signatures remain unresolved. This edition revises the [original CSCN](https://github.com/zgj19stat/FOLD/tree/2c71e264ca75b8ed959039b5f687b05bf357871c/data) by Guojun Zhu, Haofei Wang and Mingyang Ren. The [data license](data/CSCN-V2/LICENSE) applies to the tables.

Explore [CSCN Atlas](https://cscn-atlas.github.io/) in English or [Chinese](https://cscn-atlas.github.io/cn/). To check the counts in Figure 1 and the introduction, run `python paper/figures/motivation/cscn_counts.py`.

## Licenses and citation

The [MIT license](LICENSE) covers the original code and its documentation. The contributors license their rights in CSCN V2 and the derived data tables under [CC BY 4.0](data/CSCN-V2/LICENSE). Third-party rights remain with their holders. See the [source and attribution notes](data/CSCN-V2/SOURCES.md) before redistribution. Cite both the method and the data if you use the application.

* Guojun Zhu, Haofei Wang and Mingyang Ren. *SCALE: Fitting Latent Space Models to Massive High-Order Hypergraphs*. Code and replication materials. https://github.com/zgj19stat/SCALE
* *Cross-Statistics Citation Network (CSCN V2)*, 29 December 2026 snapshot. Revised author registry and article memberships derived from Guojun Zhu, Haofei Wang and Mingyang Ren, *Directed Hypergraphs: Tensor Representation, Embedding Modeling, and Community Detection*, [arXiv:2611.29655](https://arxiv.org/abs/2611.29655).
