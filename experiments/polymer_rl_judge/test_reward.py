import unittest
from reward import aggregate,utilities,validate,feasible

class RewardTests(unittest.TestCase):
    def pred(self,codes):return dict(zip(['question_'+str(i) for i in range(1,6)],codes))
    def test_maximization_direction_and_uncertainty(self):
        self.assertEqual(aggregate(self.pred([1,1,1,1,1]),'weighted'),1)
        self.assertEqual(aggregate(self.pred([4,4,5,4,2]),'weighted'),0)
        self.assertEqual(aggregate(self.pred([5,5,6,5,9]),'weighted'),0)
    def test_nominal_reason_not_arbitrary_ordinal_reward(self):
        self.assertEqual(aggregate(self.pred([2,2,3,2,1]),'mean'),aggregate(self.pred([2,2,3,2,10]),'mean'))
        self.assertAlmostEqual(aggregate(self.pred([2,2,3,2,1]),'sum'),4*aggregate(self.pred([2,2,3,2,1]),'mean'))
    def test_weights_and_separate_question(self):
        self.assertAlmostEqual(aggregate(self.pred([4,1,5,4,1]),'weighted'),.35)
        self.assertEqual(aggregate(self.pred([4,1,5,4,1]),'q2'),1)
    def test_strict_feasibility_requires_all_conditions_and_real_reason(self):
        self.assertTrue(feasible(self.pred([2,2,3,2,1])))
        self.assertFalse(feasible(self.pred([2,3,3,2,1])))
        self.assertFalse(feasible(self.pred([2,2,3,2,6])))
    def test_invalid_category_fails(self):
        with self.assertRaises(ValueError):validate(self.pred([1,1,1,1,11]))

if __name__=='__main__':unittest.main()
