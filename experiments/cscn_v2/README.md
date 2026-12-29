# CSCN V2

The coauthorship model is a degree-adjusted inner product through order 10. The citation model uses separate cited and citing coordinates with up to five authors on each side. Directions follow knowledge flow. Only the citing team loses authors shared with the cited team. Both fits use two coordinates per role and ridge regularization. Communities are assigned after fitting.

Run commands from the SCALE repository root. Use Python 3.12 with the packages listed in [the requirements file](../real_data/requirements.txt).

~~~sh
python -m pip install -r experiments/real_data/requirements.txt
python data/CSCN-V2/verify.py
python -m unittest discover tests -p 'test_cscn*.py'
python -m unittest discover tests -p 'test_real_data*.py'
~~~

## Checks from the published tables

~~~sh
python paper/cscn.py
python -m experiments.cscn_v2.themes
python paper/cscn_tables.py
~~~

The first command verifies checksums and compares the mean overlap of the two five-neighbor lists with its expectation under independent uniform sampling. It then counts ordered pairs with a shared collaborator or a shared author on the opposite citation side. For these counts it holds each focal author's five neighbors from the large fit fixed. Of the newly linked pairs, adding vertices at the local order limits reveals 383 of 441 for coauthors, 372 of 586 for cited authors and 243 of 425 for citing authors. The remaining 58, 214 and 182 pairs need higher orders in this sequence. These are descriptive counts. The second command checks the 28 English community labels from recorded title counts. The last command regenerates Tables D.1–D.3 under `paper/tables/`.

## Held-out comparisons

Run `python paper/cscn_validation.py` to verify the [D.7 records](../../results/cscn/validation/) and regenerate Tables D.4 and D.5. The [validation instructions](validation/README.md) also describe refitting from CSCN V2, reproducing the checks in the text and exporting the displayed values. The maps and shared contacts use the full data.

## Rebuild the graphs and maps

The [derived results](../../results/cscn/README.md) are included. The repository includes [CSCN V2](../../data/CSCN-V2/README.md) for graph reconstruction. It contains `version.json` and five CSV files in `data/` covering authors, papers, venues, bylines and citations. Preparation checks the freeze date (29 December 2026), the bundled manifest and the five input checksums. Use a fresh output directory. Set `CSCN_RELEASE` only if the dataset is elsewhere.

~~~sh
export SCALE_OUTPUT="$PWD/../SCALE-output"
python -m experiments.cscn_v2.run prepare
python paper/cscn.py --prepared "$SCALE_OUTPUT/prepared"
python -m experiments.cscn_v2.covered C
python -m experiments.cscn_v2.covered D
sh experiments/cscn_v2/postprocess.sh
~~~

Preparation produces 25,718 distinct coauthor teams and 173,360 distinct citation hyperedges. The second command independently recomputes all 4,395 shared-contact histories from these two graphs. The next two commands reconstruct the 400 and 256 author lists and check the identifiers. The coauthorship selection uses orders 2 and 3, then includes order 4 for the local fit. The citation selection and fit use at most two authors per side.

The postprocessing script uses the saved coordinates in `results/cscn/authors.csv` and the local fit tables. It reads the archived memberships and stability indices from `authors.csv` and `stability.csv`, rebuilds the title corpus, topics and hubs and draws both figures under `$SCALE_OUTPUT/paper/Figures`. It writes analysis tables to `$SCALE_OUTPUT/results`. In Figure 4A the within-group layout is only for display. The script recomputes a force-directed layout and verifies membership against `paper/figures/coauthorship-layout.csv`, then draws the archived layout to avoid platform-dependent shifts. Figure 4B uses fitted coordinates. The inset shows the starred author and the five marked neighbors only. Figure 5A counts authors displayed on both sides of the citation network. Figure 5B compares the selected authors by role.

Leiden can return different partitions across platforms with the same seed. Figures 4 and 5 use the recorded partition. To repeat clustering after the map build, run `CSCN_REPARTITION=1 python -m experiments.cscn_v2.projection C` and repeat for D in a separate copy of the output directory. If memberships change, the archived labels, colors and layout no longer apply. Setting `CSCN_REFIT=1` also recomputes memberships.

## Optional likelihood fits

After the graph preparation and roster checks, use the same output directory for the following commands. Each large fit uses a fixed sample and a single start. The check command verifies the stored objective and gradient and continues on that sample if the projected-gradient tolerance has not been met.

~~~sh
for job in C-scale C-uniform D-scale D-uniform; do
    python -m experiments.cscn_v2.run "$job"
    python -m experiments.cscn_v2.check "$job"
done
~~~

The local benchmarks enumerate the full likelihood. They can take hours. Run the roster commands first. The two starts use the same roster, and the smaller penalized loss determines the selected fit. The recorded selections are in [balanced-fits.csv](../../results/cscn/balanced-fits.csv).

~~~sh
for kind in C D; do
    for start in 6101 6102; do
        python -m experiments.cscn_v2.covered "$kind" --start "$start"
    done
done
~~~

The local coauthorship and citation fits go to `full-four-400/` and `local/` under `$SCALE_OUTPUT`. The roster commands above always use the archived axes. For a fresh end-to-end analysis select on the newly fitted axes by adding `--refit` to both roster commands after running `python -m experiments.cscn_v2.corpus` and the four large fits, before running either local fit. Keep that analysis separate from the roster checks. Numerical differences can change community or neighbor assignments.

After the fits, the following commands recompute the summaries in the output directory. The table scripts leave the original fit checkpoints unchanged.

~~~sh
export CSCN_REFIT=1
python -m experiments.cscn_v2.corpus
for kind in C D; do
    python -m experiments.cscn_v2.diagnostics "$kind"
    python -m experiments.cscn_v2.projection "$kind" --sizes
    python -m experiments.cscn_v2.projection "$kind"
    python -m experiments.cscn_v2.labels "$kind"
done
python -m experiments.cscn_v2.labels combine
python -m experiments.cscn_v2.balanced_summary
python -m experiments.cscn_v2.outside
for kind in C D; do python -m experiments.cscn_v2.evidence "$kind"; done
python paper/cscn_tables.py --records "$SCALE_OUTPUT/results" --dest "$SCALE_OUTPUT/paper/Tables"
unset CSCN_REFIT
~~~

The workflow for Figures 4 and 5 uses the archived coordinates above. Fitting times are elapsed seconds on one numerical thread per fit. Some fits ran concurrently on an Apple Silicon host. Times for Full include the selected initialization and optimization. Times for SCALE and Uniform include preparation and final optimization, including any continuation on the retained sample.

## Checks on the reported fits

After graph preparation, `python -m experiments.cscn_v2.reported` writes `contact-comparisons.csv`, `loss-comparisons.csv` and `partition-seeds.csv` under `$SCALE_OUTPUT/reported`. It uses saved positions for the 40-seed comparison. After all optional fits, `python -m experiments.cscn_v2.fit_checks` extracts the bound counts and the four Full start checks from the fit directories. Compare the outputs with [the saved records](../../results/cscn/README.md). The selected Full start minimizes the penalized negative log likelihood over the two starts.
