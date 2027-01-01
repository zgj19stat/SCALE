# Records of the data analysis

These tables come from the fits to the 29 December 2026 snapshot of CSCN V2 with 30,045 author records. The [order of the commands](../../experiments/cscn/README.md) shows how they were made. [SHA256SUMS](SHA256SUMS) identifies the exact files. The tables are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The underlying corpus is the [original CSCN](https://github.com/zgj19stat/FOLD/tree/2c71e264ca75b8ed959039b5f687b05bf357871c/data) by Guojun Zhu, Haofei Wang and Mingyang Ren.

The prefix `C` stands for the coauthorship hypergraph and `D` for the citation hypergraph. The roles are `Z` for coauthors, `U` for cited authors and `V` for citing authors. Author identifiers are opaque keys. Do not join different releases by display name.

## Fits

* `fits.csv` has one row per fit to all authors or to the training part of a split. `data` is `full` or the number of the split, `gamma` the budget ratio, `start` the starting value and `objective` the penalized negative log likelihood. Objectives of sampled likelihoods depend on the draws and cannot be compared across methods. `odds_bound` is an upper bound of the fitted odds of all possible citations.
* `timing.csv` holds the times. The fits were repeated for this table, each on one thread, and `iterations` and `objective` allow a comparison with `fits.csv`.

## Held-out possible hyperedges

* `coauthor-loss.csv` and `citation-loss.csv` hold the losses by split, method and order or pair of sizes. `test` counts the held-out present hyperedges. `loss` uses intercepts that match the training counts, `own` the intercepts of the fit (empty if the fit gives large odds to millions of possible teams), and `constant` is the loss of one constant probability.
* `starts.csv` holds the median position of every citation community in the fits from the three starts, after a rotation to the reported fit.
* `directions.csv` holds the held-out loss of the SCALE citation fit in the first split for different numbers of directions in the tensor.
* `nested.csv` compares fits to different training data on the same possible hyperedges, those among the authors of the small network (`target` `small`) or all of them (`all`). The columns `small`, `pairs`, `authors` and `orders` are the losses of the fits to the small network, to teams of two, to all authors at the orders of the small network and to all authors and orders.
* `frequent.csv` counts, in the first split, the absent teams that a fit gives a probability of at least one half, and the share of their members among the 100 authors with the most teams.
* `small.csv` compares SCALE with the full likelihood on the two small networks. `loss` is the enumerated penalized negative log likelihood at the final estimate.
* `same-C.csv` and `same-D.csv` hold the positions of the authors of the two small networks in the full likelihood fit to the small network (`small_x`, `small_y`, rotated) and in the SCALE fit to all authors (`large_x`, `large_y`), with the smallest objective each. `field` is the number of the community label with words in the largest number of the author's titles. In `same-*-summary.csv`, `field` is the percentage of the five nearest neighbors in the same field, `chance` that percentage for all pairs, and `titles` the rank correlation between closeness and the similarity of the titles. `same-*-fields.csv` gives the percentage of neighbors in the same field for the `authors` of every field.

## Authors and communities

* `C-authors.csv` and `D-authors.csv` have one row per author. For each role, `hyperedges` and `papers` count distinct present hyperedges and papers, `x` and `y` are the fitted positions, `group` is the community and `shown` marks the communities in the figures, those with at least 1% of the active vertices. `contacts` counts distinct coauthors, citing authors or cited authors, `robust_contacts` the fewest left after deletion of one paper, and `contacts_small` those reached in teams of two (`C`) or with at most two authors per side (`D`). `Z_map_x` and `Z_map_y` place an author within the disk of the community in Figure 4. They have no fitted scale.
* `C-links.npz` holds the pairs of coauthors as row numbers of `C-authors.csv`.
* `flows.csv` counts, for every partition and citation community, the authors shown in both roles who belong to the community in both roles (`same`), only when citing (`citing`) or only when cited (`cited`).
* `*-topics.csv` and `*-hubs.csv` list the communities and their two hubs. `only_larger` counts the members without a contact in small teams.
* `communities-*.csv` has one row per partition, for each start of the fit, for weights without a model (`flat`) and for two disjoint sets of seeds. `communities-*-ari.csv` holds the adjusted Rand indices between them, and `single_run_ari` is the mean index between single runs of the Leiden algorithm.
* `*-theme-scores.csv` counts, for every community and each of 27 [topics](../../experiments/cscn/vocabularies.json), the members with a word of the topic in a title. `selected` marks the topics of the [label](../../experiments/cscn/communities.json), which are more common there than in any other community of the role. `*-theme-summary.csv` gives the labels with the authors who have a word of the label in a title, inside and outside the community, and the numbers of such titles (`h1`, `h2`) and of all titles (`total1`, `total2`) of the two hubs. `*-theme-titles.csv` lists the titles of the hubs. `python -m experiments.cscn.themes` checks labels, shares and hubs.
* `shared.csv` counts the pairs of authors with a shared contact in the small network, among all authors with the same limits on the sizes, and at all sizes.
* `registry.csv` adds the number `R` of distinct citing papers and the h-index `h` within the corpus, both from citations between papers without a common author. `appendix` marks the 59 authors of the last table of the supplement.
