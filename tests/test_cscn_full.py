"""Compare the two local likelihood kernels and their gradients with direct enumeration."""
import unittest

from experiments.cscn_v2 import fourth, streamed
from experiments.real_data.validation import toy


class LocalFullTests(unittest.TestCase):
    def test_coauthorship_order_four(self):
        fourth.validate()

    def test_both_citation_roles_through_two(self):
        streamed.validate(toy(True))
