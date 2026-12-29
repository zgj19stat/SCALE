# Validation on held-out hyperedges

These commands reproduce Supplement D.7 and the two loss comparisons in Section 5. Run from the repository root. Figures 4 and 5 and Tables D.1–D.3 use the [full-data workflow](../README.md).

## Rebuild the tables from final records

The table script uses only the Python standard library. It checks [four aggregate files](../../../results/cscn/validation/) against their SHA256SUMS, verifies split coverage and convergence, and prints the diagnostics used in the text.

~~~sh
python paper/cscn_validation.py
~~~

The outputs are [Table D.4](../../../paper/tables/cscn-loss.tex) and [Table D.5](../../../paper/tables/cscn-recovery.tex). Use `--dest DIRECTORY` for another destination. To regenerate the bilingual Atlas data, add `--atlas PATH/validation-data.js`. This writes only the values displayed in the paper.

## Refit from the frozen CSCN V2 data

Use Python 3.12, the [real-data dependencies](../../real_data/requirements.txt) and a separate output directory. CPU fits can take hours. Use one numerical thread per process. Keep the output directory outside the checkout.

~~~sh
python -m pip install -r experiments/real_data/requirements.txt
python data/CSCN-V2/verify.py
python -m unittest discover tests -p 'test_cscn*.py'
export SCALE_OUTPUT="$PWD/../SCALE-validation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m experiments.cscn_v2.validation all
python paper/cscn_validation.py --records "$SCALE_OUTPUT/validation/records" --dest "$SCALE_OUTPUT/tables"
~~~

To run in stages, replace the `all` command with the following loop. Each job fits both designs. Completed jobs are checksum-verified before reuse. Use a new output directory if the input or fitting code changes. Each split can run in its own process after graph preparation.

~~~sh
python -m experiments.cscn_v2.run prepare
for seed in 4101 4103 4104 4105 4106
do
    for graph in C D
    do
        python -m experiments.cscn_v2.validation one --network "$graph" --seed "$seed"
    done
done
python -m experiments.cscn_v2.validation one --network D --seed 4201
python -m experiments.cscn_v2.validation collect
~~~

The fixed masks use the canonical integer ordering in the release. Seeds 4101, 4103, 4104, 4105 and 4106 index the five overlapping splits. Seed 4102 assigns the two training folds. The sampling and initialization seeds are 5101 and 6101. The two designs share the initial vector and nominal budgets within a split. Training counts from the other fold are multiplied by 2/0.9. The solvers use the D.2 likelihoods, offsets and ridge penalties. Each fit checks all sampled layers against the test mask, replays the gradient and continues on the same sample if necessary. Floating-point and optimizer differences can change fitted results across platforms.

## How the records reproduce D.7

* `diagnostics.csv` contains the training and test counts and the replayed projected gradient norm for all 22 fits. C denotes coauthorship and D denotes citations. Predictions omit offsets and penalties.
* `loss-bounds.csv` gives one row per split and order. The positive losses are exact sums over present test teams. The SCALE column `scale_upper` bounds the absent loss by summing odds over the entire order using a two-dimensional integer grid and the coefficient recursion. Each coordinate contributes a factor of at least exp(−1/8) times the sum of exp(−j²/2) for j from −5 to 5. We apply the rounding multiplier 1 + 10⁻⁷ once to the resulting bound.
* After seeing high Uniform probabilities, we examined the 30 authors appearing on the most distinct training teams, breaking ties by identifier. For orders 5–10, `possible` and both expected counts refer only to their test combinations. None was present. The Uniform lower bound adds their absent loss to the positive loss over the entire range. The omitted terms are nonnegative. Sum each side over orders before dividing, then round the bound down to two decimal places. The absent sample counts and the counts containing at least two of the 301 most frequent authors support the diagnostic in D.7. Split 1 also includes the expected counts after starting Uniform from the SCALE fit with the same Uniform sample.
* `completion.csv` records sums over queries for coauthors (Z), cited authors (U) and citing authors (V). Each position is hidden once. Candidates preserve roles, exclude repeated authors and other known answers, and belong to the test region. Hits average over tied ranks. Divide hits and eligible counts by all queries for that role and split. Divide win sums by eligible queries only. Each eligible query first averages comparisons against all other candidates with the same positive training frequency, counting a tie as one half. Give the five splits equal weight.
* `paper-split.csv` counts test pairs sharing at least one citing paper with training in each hyperedge split. For seed 4201 all references of a citing paper stay together. Pairs contributed by both groups stay in training. Absent pairs use a separate 10% hash mask. Table D.5 still averages queries. The text also averages eligible queries within each contributing paper before weighting papers equally. A distinct pair can contribute to more than one paper.

The [tests](../../../tests/test_cscn_validation.py) compare grid and subset calculations with direct enumeration, check membership and ties, exercise the directed fit and verify the published tables.

The constant-probability comparison and bounds excluding orders nine and ten are in [the additional checks](../../../results/cscn/README.md). On every split, the SCALE loss for present teams at orders five to ten exceeded the estimated total loss from one training frequency per order. On the citing side, Uniform had more top-ten hits than SCALE in each hyperedge split and the paper split. Ranking by frequency had the highest mean top-ten hit rate in both citation roles.
