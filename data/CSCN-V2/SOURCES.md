# CSCN V2 sources and attribution

The immediate source is the [original CSCN release](https://github.com/zgj19stat/FOLD/tree/2c71e264ca75b8ed959039b5f687b05bf357871c/data). It declares CC BY 4.0. Credit Guojun Zhu, Haofei Wang and Mingyang Ren, *Directed Hypergraphs: Tensor Representation, Embedding Modeling, and Community Detection* (2026), [arXiv:2611.29655](https://arxiv.org/abs/2611.29655). Identify CSCN V2 as a revision, note changes to the registry and bylines and retain the [license](LICENSE).

The author table carries `author_id` and `name`. The membership table joins `paper_id` to `author_id`. The statistics coverage index also uses these identifiers. Of 30,045 identifiers, 26,344 occur in the original release. These counts compare exact keys, names and membership pairs with that release. Each of the listed keys already appeared there.

| Prefix after `author_` | IDs | Same name | Memberships | Same pair |
|---|---:|---:|---:|---:|
| madstat | 8,512 | 8,285 | 16,402 | 13,960 |
| wos | 27 | 20 | 26 | 26 |
| wosx | 414 | 136 | 495 | 409 |
| scopus | 129 | 128 | 176 | 132 |

A prefix is a key convention. It does not establish where a name, authorship, title, year, venue, DOI or citation came from. The source tables do not specify a provider for each field. Neither the original export channel nor the terms of a particular institutional subscription can be inferred from these identifiers.

* [MADStat](https://www.tracyke.net/MADStat.html). The [DataCite registration](https://api.datacite.org/dois/10.7910/DVN/V7VUFO) for [the archived dataset](https://doi.org/10.7910/DVN/V7VUFO) reports CC0 1.0. This applies to the deposited material to the extent of the depositor's rights. The precise upstream version for individual fields is unconfirmed. Credit P. Ji, J. Jin, Z. T. Ke and W. Li (2022), [Co-citation and Co-authorship Networks of Statisticians](https://doi.org/10.1080/07350015.2021.1978469).
* `wos` and `wosx` suggest Web of Science. The meaning of `x` is unconfirmed. Field provenance and redistribution rights are unconfirmed for both prefixes. For confirmed use, credit Clarivate, Web of Science and the applicable collection and follow the [product terms](https://clarivate.com/legal-center/terms-of-business/product-service-terms/) and institutional agreement.
* `scopus` suggests Scopus. Field provenance and redistribution rights are unconfirmed. The [academic research API terms](https://dev.elsevier.com/academic_research_scopus.html) discuss specific permission for sharing. The applicability of those API terms to this collection is unconfirmed. For confirmed use, credit Scopus and Elsevier and follow the applicable [attribution requirements](https://dev.elsevier.com/policy.html).

The [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/) explains the scope of licensed rights. Check upstream permissions before redistributing fields supplied by third parties.
