"""Tiny independent checks of relocation, gates, CPU routing, and exact resume."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, resources


class RuntimeContract(unittest.TestCase):
    def setUp(self):
        scratch = core.ROOT / 'cache/runtime_contract_tests'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.package = Path(self.temporary.name)
        self.root = self.package / 'survival_complete/runs/synthetic'
        (self.root / 'provenance').mkdir(parents=True)
        self.context = patch.multiple(core, ROOT=self.root, PACKAGE=self.package,
            SHARED=self.package/'survival_complete', DATA=self.package/'Datasets',
            TCGA_PREPARED=self.package/'survival_complete/tcga/prepared')
        self.context.start()
        core.code_identity.cache_clear()
        core.input_inventory.cache_clear()

    def tearDown(self):
        self.context.stop()
        core.code_identity.cache_clear()
        core.input_inventory.cache_clear()
        self.temporary.cleanup()

    def seal(self):
        files = {str(p.relative_to(self.root)): core.sha256(p)
                 for folder in ('common', 'scripts', 'config')
                 for p in (self.root/folder).rglob('*') if p.is_file()}
        identity = core.digest(files)
        core.atomic_json(self.root/'provenance/launch_seal.json', {'files': files, 'identity': identity})
        return identity

    def test_seal_and_new_unlisted_code_are_authenticated(self):
        (self.root/'scripts').mkdir()
        p = self.root/'scripts/worker.py';p.write_text('value = 1\n')
        identity = self.seal()
        self.assertEqual(core.verify_launch_seal()['identity'], identity)
        p.write_text('value = 2\n')
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            core.verify_launch_seal()
        self.seal()
        (self.root/'scripts/unsealed.py').write_text('value = 3\n')
        with self.assertRaisesRegex(RuntimeError, 'Unsealed'):
            core.verify_launch_seal()

    def test_same_run_completion_reuse_requires_exact_artifacts(self):
        (self.root/'scripts').mkdir()
        (self.root/'scripts/worker.py').write_text('value = 1\n')
        self.seal()
        out = self.root/'breast/outputs/unit'
        out.mkdir(parents=True)
        artifact = out/'risk.csv';artifact.write_text('sample,risk\na,0.5\n')
        core.complete(out, 'unit_identity', [artifact])
        before = (out/'complete.json').read_bytes()
        self.assertTrue(core.is_complete(out, 'unit_identity'))
        self.assertEqual(before, (out/'complete.json').read_bytes())
        with self.assertRaisesRegex(RuntimeError, 'Conflicting'):
            core.is_complete(out, 'different_identity')
        artifact.write_text('sample,risk\na,-0.5\n')
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            core.is_complete(out, 'unit_identity')

    def test_sarc_and_tcga_paths_are_canonical(self):
        sarc = core.cohort_input_directory('soft_tissue_sarcoma', 'TCGA_SARC', 'm1000')
        self.assertEqual(sarc, self.package/'Datasets/soft_tissue_sarcoma/TCGA_SARC/m1000_canonical_v2')
        raw = core.cohort_input_directory('soft_tissue_sarcoma', 'TCGA_SARC', 'penalized_cox')
        self.assertEqual(raw, self.package/'Datasets/soft_tissue_sarcoma/TCGA_SARC/native')
        self.assertEqual(core.TCGA_PREPARED, self.package/'survival_complete/tcga/prepared')
        self.assertEqual(core.historical_cox_root(True), self.package/'survival_complete/tcga/baselines/penalized_cox_bic')

    def test_writes_cannot_escape_this_run(self):
        with self.assertRaises(ValueError):
            core.atomic_json(self.package/'Datasets/forbidden.json', {})

    def test_registered_inputs_reject_conflicting_receipts(self):
        (self.root/'config').mkdir()
        p = self.package/'Datasets/input.txt';p.parent.mkdir();p.write_text('input')
        item = core.record(p)
        core.atomic_json(self.root/'config/input_records.json', {'files': [item, {**item, 'sha256': 'changed'}]})
        with self.assertRaisesRegex(RuntimeError, 'Conflicting'):
            core.input_inventory()

    def test_gpu_partition_excludes_all_raw_units(self):
        settings = {'max_concurrent_gpu_jobs': 11, 'gpu_profiles': {
            'small': {'gres': 'gpu:2g.20gb:1', 'max_concurrent_jobs': 8, 'families': ['m1000', 'bulkformer']},
            'large': {'gres': 'gpu:7g.79gb:1', 'max_concurrent_jobs': 3, 'families': ['bulkrnabert']}}}
        jobs = [{'family': f} for f in ('m1000', 'penalized_cox', 'bulkformer', 'bulkrnabert')]
        self.assertEqual(resources.partition_jobs(jobs, settings), {'small': [0, 2], 'large': [3]})
        with self.assertRaisesRegex(ValueError, 'Unassigned'):
            resources.profile_for_job(jobs[1], settings)
        self.assertEqual(resources.array_spec([12, 159, 375, 380], 20), '12,159,375,380%20')


if __name__ == '__main__':
    unittest.main()
