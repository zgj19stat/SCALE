# Data analysis: coauthorship and citations in CSCN V2

The programs read the tables in `data/CSCN-V2/` and write to the folder named by `SCALE_OUTPUT`, by default `SCALE-output` next to the repository. Each file describes its options and output at the top. The commands below repeat the analysis of Section 5 and of the supplement on the data analysis in order.

```sh
export SCALE_OUTPUT="$PWD/output/cscn"
python -m experiments.cscn.graphs                               # both hypergraphs, checked against the released counts

# Fits to all authors from three starts
for s in 0 1 2; do
  python -m experiments.cscn.coauthor_fit full scale --start $s
  python -m experiments.cscn.citation_fit full scale --start $s
done
python -m experiments.cscn.citation_fit full uniform

# Five held-out splits
for k in 4101 4103 4104 4105 4106; do
  python -m experiments.cscn.coauthor_fit $k degree scale uniform orderwise
  python -m experiments.cscn.coauthor_fit $k uniform orderwise --gamma 16
  python -m experiments.cscn.coauthor_fit $k orderwise --gamma 64
  python -m experiments.cscn.citation_fit $k scale uniform
  python -m experiments.cscn.nested C $k                        # fits to different training data
  python -m experiments.cscn.nested D $k
done
for k in 4 6 8 16; do python -m experiments.cscn.citation_fit 4101 scale --directions $k; done
python -m experiments.cscn.frequent                             # likely absent teams under every method

# Nesting effects: higher odds for a team inside a larger present team
for k in 4101 4103 4104 4105 4106; do python -m experiments.cscn.coauthor_fit $k nesting nesting-degree; done
for s in 0 1 2; do python -m experiments.cscn.coauthor_fit full nesting --start $s; done

# Two small networks with an enumerated likelihood (up to an hour per fit)
python -m experiments.cscn.small C --starts 1 2 3 4 5 6
for k in C D; do for s in 1 2 3; do python -m experiments.cscn.small $k --starts $s --full; done; done

# Communities, map, hubs, labels, shared contacts
for k in C D; do
  python -m experiments.cscn.communities $k
  python -m experiments.cscn.maps $k
  python -m experiments.cscn.labels $k
done
python -m experiments.cscn.nesting                              # estimates, losses and communities with nesting effects
for k in C D; do python -m experiments.cscn.same $k; done       # the same authors in the small and the large fits
python -m experiments.cscn.shared
python -m experiments.cscn.corpus

python -m experiments.cscn.timing --data full                   # times
python -m experiments.cscn.timing --data 4101 4103 4104 4105 4106
python -m experiments.cscn.summarize                            # records for results/cscn
```

The fits do not depend on each other except where the order above shows it: `nested` and `frequent` read the fits of the split, `communities` reads the three fits to all authors, and `nesting` reads its own fits, the fits without nesting effects and the communities. Fits can run in parallel on separate cores. For the article, the coauthorship fits of the two `timing` commands ran at the same time, each on its own core. The citation fits were timed one after the other.

Run `python -m experiments.cscn.themes` to check the labels and hubs against the published counts and titles.
