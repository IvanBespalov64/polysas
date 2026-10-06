import unittest
import numpy as np
from rdkit.DataStructs.cDataStructs import ExplicitBitVect
from cross_validate import similarity_groups, summarize, METRICS


class CrossValidationTests(unittest.TestCase):
    def test_similar_chain_stays_together_even_when_endpoints_are_distant(self):
        def fp(bits):
            vector = ExplicitBitVect(32)
            for bit in bits:
                vector.SetBit(bit)
            return vector
        # AB=.9, BC=.9, AC=.8: cluster by transitive closure, not just a center.
        fingerprints = [fp(range(9)), fp(range(10)), fp(range(1, 10)), fp(range(20, 30))]
        groups, edges = similarity_groups(fingerprints, threshold=.85)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])
        self.assertNotEqual(groups[2], groups[3])
        self.assertEqual(set(edges), {(1, 0), (2, 1)})

    def test_fold_dispersion_is_sample_variance(self):
        scores = [{metric: value for metric in METRICS} for value in [.1, .2, .3, .4, .5]]
        for result in summarize(scores).values():
            self.assertAlmostEqual(result['mean'], .3)
            self.assertAlmostEqual(result['variance'], .025)
            self.assertAlmostEqual(result['std'], np.sqrt(.025))


if __name__ == '__main__':
    unittest.main()
