import unittest
from openrouter_jev import body_for, parse_decisions
from experiment import KEYS, OPTIONS


class JevTests(unittest.TestCase):
    def test_target_labels_are_never_sent(self):
        target = {'id': 'secret_id', 'smiles': '*CC*', 'labels': {'secret_gold': 99}}
        demo = {'smiles': '*CO*', 'labels': {'question_1': 2, 'question_2': None}}
        body = body_for([demo], target)
        self.assertEqual(body['state']['target'], {'smiles': '*CC*'})
        self.assertEqual(body['state']['expert_examples'][0]['assessments'],
                         {'question_1': OPTIONS[0][1]})
        self.assertEqual(len(body['questions']), 5)

    def test_strict_choice_mapping(self):
        raw = {'answers': {k: {'type': 'choice', 'choice': 'option_2'} for k in KEYS}}
        self.assertEqual(parse_decisions(raw), dict.fromkeys(KEYS, 2))
        raw['answers']['question_1']['choice'] = 'option_6'
        with self.assertRaises(ValueError):
            parse_decisions(raw)
