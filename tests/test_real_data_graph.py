import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.real_data.data import RealGraph, build_graphs, config
from experiments.real_data.reference import directed_full_layer, full_layers, induced
from experiments.real_data.validation import domain, toy


class GraphTests(unittest.TestCase):
    def test_overlap_before_truncation_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            files = {
                "authors": "author_id,name\na,Joe\nb,Joe\nc,H\nd,P\ne,R\n",
                "venues": "venue_id,field\nv,A\n",
                "papers": "paper_id,venue_id,field,year\n"
                + "".join(f"{i},v,A,2020\n" for i in range(6)),
                "paper_authors": "paper_id,author_id\n0,a\n0,b\n0,c\n1,c\n1,d\n2,d\n2,c\n3,b\n4,e\n",
                "citations": "citing_paper_id,cited_paper_id\n1,0\n2,0\n0,1\n3,0\n3,5\n4,0\n",
            }
            for name, body in files.items():
                (path / (name + ".csv")).write_text(body)
            graphs, freq, stats = build_graphs(path, dict(config(), coauthor_max=2, citation_max=2, remove_shared_from="both"))
            c, d = graphs["C"], graphs["D"]
            np.testing.assert_array_equal(c.observed[2], [[2, 3]])
            np.testing.assert_array_equal(freq["C"][2], [2])
            np.testing.assert_array_equal(d.observed[2, 1], [[0, 1, 8]])
            np.testing.assert_array_equal(d.observed[1, 2], [[3, 5, 6]])
            np.testing.assert_array_equal(freq["D"][2, 1], [2])
            self.assertEqual(d.observed[1, 1].shape, (0, 2))
            self.assertEqual((stats["missing"], stats["empty"], stats["too_large"]), (1, 1, 1))

    def test_one_sided_shared_authors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            # The citing and cited teams are {b,c} and {a,b}. The last two
            # records exercise a proper subset and identical teams.
            files = {
                "authors": "author_id,name\na,A\nb,B\nc,C\nd,D\n",
                "venues": "venue_id,field\nv,A\n",
                "papers": "paper_id,venue_id,field,year\n"
                + "".join(f"{i},v,A,2020\n" for i in range(4)),
                "paper_authors": "paper_id,author_id\n0,a\n0,b\n1,b\n1,c\n2,b\n3,a\n3,b\n",
                "citations": "citing_paper_id,cited_paper_id\n1,0\n1,3\n2,0\n3,0\n",
            }
            for name, body in files.items():
                (path / (name + ".csv")).write_text(body)
            def build(side, cap=2):
                return build_graphs(path, dict(coauthor_max=2, citation_max=cap,
                                               remove_shared_from=side))
            for side, key, row, empty in [
                ("both", (1, 1), [0, 6], 2),
                ("citing", (2, 1), [0, 1, 6], 2),
                ("cited", (1, 2), [0, 5, 6], 1),
            ]:
                graphs, freq, stats = build(side)
                self.assertEqual(stats["empty"], empty)
                np.testing.assert_array_equal(graphs["D"].observed[key], [row])
                np.testing.assert_array_equal(freq["D"][key], [2])
            self.assertEqual(build("both", 1)[2].get("too_large", 0), 0)
            self.assertEqual(build("citing", 1)[2]["too_large"], 2)
            self.assertEqual(build("cited", 1)[2]["too_large"], 2)
            with self.assertRaises(ValueError):
                build("invalid")

    def test_invalid_rows(self):
        for invalid in ([[0, 4]], [[1, 2]], [[0, 5], [0, 5]], [[2, 5], [0, 5]]):
            with self.assertRaises(ValueError):
                RealGraph(tuple(range(4)), True, {(1, 1): np.array(invalid, np.int32)})

    def test_exhaustive_directed_order_and_labels(self):
        for k in [(1, 2), (2, 1), (2, 2), (3, 2)]:
            edges = domain(7, k)
            batches = directed_full_layer(7, k, edges[::7], batch_size=23)
            for _ in range(2):
                rows = list(batches())
                x = np.vstack([r[0] for r in rows])
                y = np.concatenate([r[1] for r in rows])
                np.testing.assert_array_equal(x, edges)
                np.testing.assert_array_equal(x[y], edges[::7])

    def test_induced_roles(self):
        for directed in (True, False):
            g = toy(directed)
            small = induced(g, 6)
            bigger = induced(g, 8)
            self.assertEqual(small.authors, bigger.authors[:6])
            for k, rows in small.observed.items():

                def groups(row, graph):
                    return frozenset((i // graph.n, graph.authors[i % graph.n]) for i in row)

                expected = [
                    groups(x, g)
                    for x in g.observed[k]
                    if all(g.authors[i % g.n] in small.authors for i in x)
                ]
                self.assertCountEqual(expected, [groups(x, small) for x in rows])

    def test_full_guard(self):
        g = RealGraph(tuple(range(100)), False, {9: np.empty((0, 9), np.int32)})
        with self.assertRaises(ValueError):
            full_layers(g)
