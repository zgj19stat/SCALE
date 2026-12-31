"""Labels of the communities and the title words behind them, with the standard library.

`vocabularies.json` defines topics of statistics by title words. `communities.json` gives each community, in the
order of its number, one or two topics that are more common there than in any other community of the role.

    python -m experiments.cscn.themes          recomputes the labels from the published counts
"""

import csv
import json
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOCAB = json.loads((HERE / "vocabularies.json").read_text(encoding="utf8"))
COMMUNITIES = json.loads((HERE / "communities.json").read_text(encoding="utf8"))
PATTERNS = {k: re.compile(r"\b(?:" + v["pattern"] + r")\b") for k, v in VOCAB.items()}
SHARE = 0.25  # of the titles of a hub


def topics(role, group):
    return COMMUNITIES[role][int(group) - 1]


def name(keys, language="en"):
    first, *rest = (VOCAB[k][language] for k in keys)
    return " & ".join([first] + [v[0].lower() + v[1:] for v in rest])


def match(title, keys):
    """The distinct words of the title that belong to one of the topics."""
    text = " ".join(re.findall("[a-z0-9]+", unicodedata.normalize("NFKC", title).lower()))
    return sorted({m.group() for k in keys for m in PATTERNS[k].finditer(text)})


def verify(folder):
    """Check the published labels, shares, hubs and titles of both hypergraphs."""

    def read(table):
        rows = []
        for kind in "CD":
            with (folder / f"{kind}-{table}.csv").open(encoding="utf8", newline="") as f:
                rows += csv.DictReader(f)
        return rows

    summary = {r["group"]: r for r in read("theme-summary")}
    assert set(summary) == {f"{r}{i}" for r, v in COMMUNITIES.items() for i in range(1, len(v) + 1)}
    share, chosen = {}, set()
    for v in read("theme-scores"):
        share[v["group"], v["key"]] = int(v["hits"]) / int(v["members"])
        if int(v["selected"]):
            chosen.add((v["group"], v["key"]))
    assert len(share) == len(summary) * len(VOCAB)
    titles = {}
    for v in read("theme-titles"):
        words = match(v["title"], topics(v["group"][0], v["group"][1:]))
        assert " | ".join(words) == v["matches"], v["title"]
        titles.setdefault((v["group"], v["hub"]), []).append(bool(words))
    for g, row in summary.items():
        keys = topics(g[0], g[1:])
        assert (row["key"], row["topic"]) == ("+".join(keys), name(keys)), g
        assert {k for h, k in chosen if h == g} == set(keys), g
        for k in keys:
            assert all(share[g, k] > share[h, k] for h in summary if h[0] == g[0] and h != g), (g, k)
        for i in "12":
            hits, total = int(row["h" + i]), int(row["total" + i])
            assert (sum(titles[g, i]), len(titles[g, i])) == (hits, total) and hits >= SHARE * total, g
    for role in COMMUNITIES:
        assert len({summary[g]["topic"] for g in summary if g[0] == role}) == len(COMMUNITIES[role])
    print(f"Verified {len(summary)} labels from {len(VOCAB)} topics and the titles of their hubs.")


if __name__ == "__main__":
    verify(HERE.parents[1] / "results" / "cscn")
