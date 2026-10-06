import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from experiment import prepare, examples, messages, parse_response, metrics

class ExperimentTests(unittest.TestCase):
    def test_grouping_nested_demos_and_no_test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source.json'
            def row(s,v):
                return dict(smiles=s, **{f'question_{i}':v for i in range(1,6)})
            source.write_text(json.dumps({'a':[row('*CC*',1),row('*CC*',2),row('*CO*',1)],
                                          'b':[row('*CC*',1),row('*CN*',2),row('*CS*',2)]}))
            prepare(SimpleNamespace(input=source, output=tmp, split_seed=42,seeds=[17,42]))
            m=json.loads((Path(tmp)/'manifest.json').read_text())
            self.assertEqual(m['counts']['unique_structures'],4)
            self.assertFalse({r['id'] for r in m['test']} & {r['id'] for r in m['demo_pool']})
            self.assertEqual(examples(m,17,1), examples(m,17,2)[:1])
            target=m['test'][0]
            self.assertEqual(messages([],target)[-1]['content'], 'SMILES: '+target['smiles'])
            cc=next(r for r in m['demo_pool']+m['test'] if r['smiles']=='*CC*')
            self.assertIsNone(cc['labels']['question_1'])
    def test_parse_rejects_bool_and_out_of_range(self):
        valid={f'question_{i}':1 for i in range(1,6)}
        self.assertEqual(parse_response('<think>x</think>```json\n'+json.dumps(valid)+'\n```'),valid)
        with self.assertRaises(ValueError):
            parse_response(None)
        for value in [True,0,99]:
            with self.assertRaises(ValueError):
                parse_response(json.dumps({**valid,'question_1':value}))
    def test_missing_and_unseen_predictions_penalized(self):
        result=metrics([(1,1),(2,None),(2,5)],list(range(5)))
        self.assertAlmostEqual(result['accuracy'],1/3)
        self.assertEqual(result['invalid'],1)
        self.assertEqual(result['macro_f1'],0.5)

if __name__=='__main__': unittest.main()
