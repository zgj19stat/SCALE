# Cross-Statistics Citation Network (CSCN V2)

CSCN links statistics papers to papers in biology, computer science and economics. This edition revises the author registry and paper memberships of the [original CSCN data](https://github.com/zgj19stat/FOLD/tree/2c71e264ca75b8ed959039b5f687b05bf357871c/data) by Guojun Zhu, Haofei Wang and Mingyang Ren. The source-year window is 2005–2024. A paper can appear in a later issue. Every paper outside statistics cites or is cited by a statistics paper. The corpus covers 16 statistics journals and 26 other venues. Some works have no DOI.

Use the 29 December 2026 snapshot with 30,045 author records and 125,305 paper memberships. Check the freeze date in `version.json` and the file digests in `SHA256SUMS` before combining tables. Treat author IDs as opaque keys. Their prefixes have no role in identifying the release.

Run `python3 verify.py` with Python 3.10 or later to validate hashes, keys, counts, position constraints and both network constructions. No external packages or downloads are needed.

## Tables

| File | Rows | Key or unit |
|---|---:|---|
| data/venues.csv | 42 | venue_id |
| data/papers.csv | 43,950 | paper_id |
| data/authors.csv | 30,045 | author_id |
| data/paper_authors.csv | 125,305 | paper_id, author_id |
| data/citations.csv | 252,839 | citing_paper_id, cited_paper_id |
| coverage/papers.csv | 43,950 | paper_id |
| coverage/statistics_positions.csv | 79,089 | paper_id, position |

Use the same release for all joins. Each author ID occurs at most once per paper. The pair table does not encode byline order. Two names can refer to one person and two people can share a name. IDs identify records within this edition. Corrections can change their interpretation across releases.

## Registry scope

We checked authorship roles, resolved misattributions and compared names, affiliations, collaborators, publication records and author bibliographies. The systematic search for missing individual authors covered the 16 statistics journals. One paper can establish eligibility. A new record requires evidence beyond the name on the paper. We checked byline order and initials against source lists and used records such as personal or institutional bibliographies, author-deposited works and documented corrections, checked against the particular byline and competing identities. A matching name, an affiliation or a shared identifier alone does not establish identity. We kept discussions and replies distinct and counted individually credited authors separately from group labels. Explicit collaborators without evidence of authorship do not enter as new authors.

The registry remains selective. We retained established links when the evidence gave no adequate basis for reassignment or removal. Among them, 3,977 links on papers outside statistics have unresolved contributor roles. The count on each paper is in `role_uncertain`. No member list was added wholesale. There are 39,073 papers with linked IDs and 4,877 without any. A paper with no linked author still contributes to the corpus totals. Of the 30,045 registry records, 30,039 have at least one paper. Six identifiers retained for continuity are listed in `version.json`. Five are aliases and one lost its only link after an attribution correction. All six remain in the risk sets and none enters the maps.

## Reading the coverage files

`linked` counts the IDs used for analysis. `byline_n` is the reference count of individual authors where a comparable list could be established. It is blank if the list or the scope of group authorship remains uncertain. The basis is one list (`single`), compatible lists (`compatible`), a specific byline or contributor review (`reviewed`), or `unknown`. Overlapping indexes can draw on the same deposit. The difference `gap` is measured in positions. Equal counts do not establish that the people agree.

| Scope | Papers | Comparable | Equal counts | Reference positions | Linked on comparable papers |
|---|---:|---:|---:|---:|---:|
| Statistics | 28,714 | 28,442 | 22,103 | 78,473 | 69,221 |
| Other fields | 15,236 | 14,409 | 4,355 | 100,903 | 36,389 |
| All | 43,950 | 42,851 | 26,458 | 179,376 | 105,610 |

The position index is a separate inventory for statistics. Its within-paper keys refer to source-list slots and can differ from final publisher order. The three counts `aligned`, `provisional` and `unresolved` sum to `positions`. There are 69,781 slots assigned to a linked ID, 692 with a provisional identity and 8,616 other unresolved slots, including source and scope disputes. Only assigned positions have an ID in this index. A registered author can lack a reliable slot. The index includes reports of uncertain scope, so its totals need not match the individual byline counts. Use the pair table for graph construction.

## Network construction

Both analyses use the entire registry as the candidate population. Team size counts linked IDs. For coauthorship, retain a paper if the team has 2 to 10 members. For knowledge flow, keep the full cited team and remove its members from the citing team. Retain the ordered pair if each side then has 1 to 5 members. Collapse repeated sets or repeated ordered pairs.

| Network | Eligible records | Distinct edges | Active IDs |
|---|---:|---:|---:|
| Coauthorship | 30,356 | 25,718 | 26,298 |
| Citation | 191,097 | 173,360 | 22,863 |

The citation network has 17,839 active cited authors and 19,165 active citing authors. These roles overlap. A paper with a long published byline may still have a short linked team. Adding an upper bound on known byline size to the coauthorship and cited sides would remove 1,032 coauthorship edges and 4,660 citation edges. The citing side depends on shared identities and cannot be reconstructed from the two byline counts. These comparisons concern the edge sets.

## Attribution

Please cite CSCN V2 and Guojun Zhu, Haofei Wang and Mingyang Ren, [Directed Hypergraphs: Tensor Representation, Embedding Modeling, and Community Detection](https://arxiv.org/abs/2611.29655). The [CC BY 4.0 license](LICENSE) applies to rights held by the contributors. See [source notes](SOURCES.md) for upstream rights. This edition includes corrections to article and venue records, citations, author identities and paper memberships relative to the original release and adds coverage tables.
