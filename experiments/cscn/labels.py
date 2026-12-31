"""Shares of the topics in the communities and the titles of the hubs. No title enters the fit or the grouping.

    python -m experiments.cscn.labels C        after maps C
    python -m experiments.cscn.labels D

The topics and the label of each community are in `themes.py`. An author counts for a topic if one of the
author's papers has a word of the topic in its title.
"""

import argparse

import pandas as pd

from experiments.cscn import graphs
from experiments.cscn.corpus import corpus, written
from experiments.cscn.themes import VOCAB, match, name, topics


def run(kind, folder=graphs.OUT):
    persons, communities, hubs = (
        pd.read_csv(folder / f"{kind}-{table}.csv", keep_default_na=False)
        for table in ("authors", "topics", "hubs")
    )
    papers, of = corpus()[0], written()
    found = {k: {p for p, v in papers.items() if match(v["title"], [k])} for k in VOCAB}
    scores, summary, log = [], [], []
    for t in communities.itertuples():
        g, keys = t.role + str(t.group), topics(t.role, t.group)
        active = persons[persons[t.role + "_group"] != ""]
        inside = active[t.role + "_group"] == g
        hits = lambda chosen: active.author_id.map(
            lambda i: any(p in found[k] for p in of[i] for k in chosen)
        )
        scores += [
            dict(
                group=g, key=k, hits=int(hits([k])[inside].sum()), members=t.members, selected=int(k in keys)
            )
            for k in VOCAB
        ]
        both = hits(keys)
        row = dict(
            group=g,
            key="+".join(keys),
            topic=name(keys),
            members=t.members,
            in_hits=int(both[inside].sum()),
            in_total=int(inside.sum()),
            out_hits=int(both[~inside].sum()),
            out_total=int((~inside).sum()),
        )
        for h in hubs[(hubs.role == t.role) & (hubs.group == t.group)].itertuples():
            words = {p: match(papers[p]["title"], keys) for p in sorted(of[h.author_id])}
            row |= {
                f"hub{h.rank}": h.name,
                f"h{h.rank}": sum(map(bool, words.values())),
                f"total{h.rank}": len(words),
            }
            log += [
                dict(
                    group=g,
                    hub=h.rank,
                    author_id=h.author_id,
                    paper=p,
                    doi=papers[p]["doi"],
                    title=papers[p]["title"],
                    matches=" | ".join(w),
                )
                for p, w in words.items()
            ]
        summary.append(row)
        print(*row.values(), flush=True)
    for table, rows in (("scores", scores), ("summary", summary), ("titles", log)):
        pd.DataFrame(rows).to_csv(folder / f"{kind}-theme-{table}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices="CD")
    run(p.parse_args().kind)
