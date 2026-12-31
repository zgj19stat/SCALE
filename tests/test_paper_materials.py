from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import cscn_statements  # noqa: E402, F401
import statements  # noqa: E402


class Statements(unittest.TestCase):
    def test_statements(self):
        """The numbers written out in the text follow from the records."""
        self.assertEqual(statements.main(), [])
