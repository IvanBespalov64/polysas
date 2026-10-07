"""Role changes must preserve each teacher's prompt and report provenance."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


class JudgeRoleTests(unittest.TestCase):
    def test_swapping_roles_preserves_model_demonstrations(self):
        def load(training, auditor):
            with patch.dict(os.environ, {'POLYSAS_TRAIN_JUDGE': training,
                                         'POLYSAS_AUDIT_JUDGE': auditor}):
                spec = importlib.util.spec_from_file_location('role_test_node', HERE / 'judge_node.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
        deep = 'deepseek/deepseek-v4.1-flash'
        qwen = 'qwen/qwen3.8-flash'
        original, swapped = load(deep, qwen), load(qwen, deep)
        self.assertEqual(original.DEMO_SHOTS, swapped.DEMO_SHOTS)
        self.assertEqual(swapped.MODELS, {'train': qwen, 'audit': deep})
        self.assertEqual(swapped.DEMO_SHOTS[qwen], 16)
        self.assertEqual(swapped.DEMO_SHOTS[deep], 21)

    def test_report_labels_the_actual_training_and_audit_judges(self):
        from summarize import summarize
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'config.json').write_text(json.dumps({
                'train_judge': 'qwen/qwen3.8-flash',
                'audit_judge': 'deepseek/deepseek-v4.1-flash'}))
            (base / 'status.json').write_text('{}')
            summarize(base)
            report = (base / 'REPORT.md').read_text()
            self.assertIn('qwen/qwen3.8-flash задаёт награду обучения', report)
            self.assertIn('deepseek/deepseek-v4.1-flash оценивает', report)
            self.assertIn('| qwen/qwen3.8-flash взвешенная | deepseek/deepseek-v4.1-flash взвешенная |', report)


if __name__ == '__main__':
    unittest.main()
