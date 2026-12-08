"""Scientific parity binds source content without importing any former run."""
from pathlib import Path
import ast
import hashlib
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScientificParity(unittest.TestCase):
    def test_accepted_gpu_preprocessing_and_objectives_are_identical(self):
        contract = json.loads((ROOT/'tests/scientific_parity.json').read_text())
        for path, expected in contract['files'].items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(), expected)
        source = (ROOT/'common/training.py').read_text()
        functions = {node.name: node for node in ast.parse(source).body
                     if isinstance(node, ast.FunctionDef)}
        for name, expected in contract['training_functions'].items():
            with self.subTest(function=name):
                actual = hashlib.sha256(ast.get_source_segment(source, functions[name]).encode()).hexdigest()
                self.assertEqual(actual, expected)

    def test_accepted_raw_numerics_are_identical(self):
        contract = json.loads((ROOT/'config/numerical_contract.json').read_text())
        for path, expected in contract['scientific_files'].items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(), expected)

    def test_no_old_execution_imports_or_scheduler_actions(self):
        forbidden = ('common.correction', 'common.reuse', 'original_glmnet_core',
                     'survival_complete_glmnet_v3', 'survival_complete_sts_v2',
                     'subprocess.run([\'scancel\'', 'subprocess.run(["scancel"')
        for folder in ('common', 'scripts'):
            for path in (ROOT/folder).glob('*.py'):
                with self.subTest(path=path.name):
                    text = path.read_text()
                    for token in forbidden:
                        self.assertNotIn(token, text)


if __name__ == '__main__':
    unittest.main()
