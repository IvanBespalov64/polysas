import unittest
from select_and_continue import choose, summarize_metrics, SEEDS, HOLDOUT_SEEDS


class SelectionTests(unittest.TestCase):
    def test_collapsed_high_score_cannot_win(self):
        collapsed = {'eligible': False, 'committee_mean': .95, 'intdiv': .2}
        sound = {'eligible': True, 'committee_mean': .5, 'intdiv': .85}
        self.assertEqual(choose({'collapsed': collapsed, 'sound': sound}), 'sound')
        with self.assertRaises(RuntimeError):
            choose({'collapsed': collapsed})

    def test_committee_uses_both_judges_and_variation_across_seeds(self):
        metrics = []
        for score in [.2, .4, .6]:
            metrics.append({'n': 128, 'train': {'weighted_reward': score},
                            'audit': {'weighted_reward': score+.2}, 'valid_fraction': .9,
                            'diversity': {'canonical_unique_fraction_valid': .95,
                                          'internal_diversity_valid': .8}})
        result = summarize_metrics(metrics)
        self.assertAlmostEqual(result['committee_mean'], .5)
        self.assertAlmostEqual(result['committee_seed_sd'], .2)
        self.assertEqual(result['n'], 384)
        self.assertTrue(result['eligible'])

    def test_holdout_seeds_are_new(self):
        self.assertFalse(set(SEEDS) & set(HOLDOUT_SEEDS))


if __name__ == '__main__':
    unittest.main()
