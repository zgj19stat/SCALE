import unittest
import pandas as pd
from paper.section5 import embedded_tables, ROOT


class PaperMaterials(unittest.TestCase):
    def test_embedded_tables(self):
        tables = [p.read_text() for p in sorted((ROOT/'tables').glob('cscn-*.tex'))]
        doc = '\n'.join(tables)
        self.assertEqual(embedded_tables(doc), [])
        for text in tables:
            self.assertTrue(embedded_tables(doc.replace(text, '')))
            for i, block in enumerate(text.split(r'\begin{table}')[1:]):
                bad = doc.replace(block, block.replace(r'\bottomrule', r'1 \bottomrule', 1))
                self.assertTrue(embedded_tables(bad), i)

    def test_saved_diagnostics(self):
        root = ROOT.parent/'results'/'cscn'
        checks = pd.read_csv(root/'fit-checks.csv')
        self.assertEqual(checks.degree_at_bound.dropna().tolist(), [50, 1367])
        self.assertTrue((checks.position_at_bound.dropna() == 0).all())
        full = checks.loc[checks.method == 'Full']
        self.assertEqual(set(zip(full.network, full.start)),
                         {(k, s) for k in 'CD' for s in (6101, 6102)})
        self.assertTrue((full.replayed_pg <= 3.e-6).all())
        loss = pd.read_csv(root/'loss-comparisons.csv')
        self.assertEqual(len(loss), 5)
        self.assertTrue((loss.scale_present > loss.constant_estimate).all())
        self.assertGreater(loss.ratio_2_10.min(), 15.)
        self.assertGreater(loss.ratio_5_10.min(), 72.)
        contacts = pd.read_csv(root/'contact-comparisons.csv')
        self.assertEqual(contacts.loc[contacts.pairs == 'full_nn', 'full'].item(), 788)
        all_pairs = contacts[contacts.pairs == 'all']
        self.assertEqual((100*(all_pairs.full-all_pairs.expanded) /
                          (all_pairs.full-all_pairs.small)).round(1).tolist(), [43.5, 44.1])
        seeds = pd.read_csv(root/'partition-seeds.csv')
        self.assertEqual(len(seeds), 780)
        self.assertAlmostEqual(seeds.ari.median(), .52, places=2)


class Statements(unittest.TestCase):
    def test_statements(self):
        """The numbers written out in the text of Sections 1, 2 and 4 follow from the records."""
        import statements
        self.assertEqual(statements.main(), [])
