import unittest
from ordinal_report import ordinal_scores


class OrdinalTests(unittest.TestCase):
    def test_uncertainty_is_not_an_adjacent_category(self):
        result = ordinal_scores([(4, 5), (3, 4), (2, 2), (5, 4), (None, 1)], 4)
        self.assertEqual(result['n'], 3)
        self.assertAlmostEqual(result['exact'], 1/3)
        self.assertAlmostEqual(result['within_1'], 2/3)
        self.assertAlmostEqual(result['within_2'], 2/3)

    def test_q3_full_scale_and_missing_prediction(self):
        result = ordinal_scores([(5, 3), (1, 2), (2, None), (6, 5)], 5)
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['exact'], 0)
        self.assertAlmostEqual(result['within_1'], 1/3)
        self.assertAlmostEqual(result['within_2'], 2/3)
