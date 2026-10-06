import json
import unittest
from pathlib import Path
import numpy as np
from train import score
from features import featurize


class PipelineTests(unittest.TestCase):
    def test_fixed_partition_and_expert_exclusion(self):
        root=Path(__file__).resolve().parent
        m=json.loads((root/'data/manifest.json').read_text())
        h=json.loads((root/'data/human_manifest.json').read_text())
        train={r['smiles'] for r in m['structures'] if r['partition']=='qwen_train'}
        test={r['smiles'] for r in m['structures'] if r['partition']=='grok_test'}
        experts={r['smiles'] for r in h['demo_pool']+h['test']}
        self.assertEqual((len(train),len(test)),(1800,200))
        self.assertFalse(train & test)
        self.assertFalse((train|test) & experts)

    def test_uncertainty_does_not_count_as_adjacent_and_q5_is_nominal(self):
        gold=np.array([[4,4,5,4,1],[None,None,None,None,10]],dtype=object)
        pred=np.array([[5,5,6,5,2],[1,1,1,1,9]])
        result=score(gold,pred)
        self.assertEqual(result['mean_exact_5q'],0)
        self.assertEqual(result['mean_within1_ordinal_4q'],0)
        self.assertNotIn('within_1',result['questions']['question_5'])

    def test_features_identical_for_equivalent_smiles_and_finite(self):
        X,names=featurize(['*CCO*','*OCC*'])
        self.assertEqual(len(names),X.shape[1])
        self.assertTrue(np.isfinite(X).all())
        np.testing.assert_allclose(X[0],X[1],atol=1e-5)


if __name__=='__main__':unittest.main()
