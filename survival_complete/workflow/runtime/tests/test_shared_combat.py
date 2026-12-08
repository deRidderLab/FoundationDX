"""Exercise pooled ComBat identity, reuse, and batch alignment with tiny fixtures."""

from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, shared_combat


class SharedCombatTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.package = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=Path.cwd())))
        self.root = self.package / 'survival_complete/runs/fixture'
        self.data = self.package / 'Datasets'
        self.settings = {'design': 'tcga-external', 'tasks': list(shared_combat.TASKS), 'sva_version': '3.54.0'}
        stack.enter_context(patch.multiple(core, PACKAGE=self.package, ROOT=self.root, DATA=self.data))
        stack.enter_context(patch.object(core, 'config', return_value=self.settings))
        stack.enter_context(patch.object(core, 'code_identity', return_value='test-seal'))
        for receipt in ('cpu_gate', 'staging', 'prepared', 'encoders'):
            core.atomic_json(self.root / 'provenance' / (receipt + '.json'), {})
        script = self.root / 'scripts/run_sva_combat.R'
        script.parent.mkdir()
        script.write_text('fixture')
        self.cohorts = [{'dataset_id': cohort, 'n': 2} for cohort in ('tcga_skcm', 'other')]
        self.batch = pd.DataFrame({'sample_id': ['T1', 'T2', 'E1', 'E2'],
                                   'dataset_id': ['tcga_skcm', 'tcga_skcm', 'other', 'other']})
        self.registry = self.batch.assign(microarray=False)
        self.genes = ['gene_a', 'gene_b', 'gene_c']
        self.values = np.array([[1, 2, np.nan], [2, 1, 1], [3, 1, 0], [4, 2, 2]], dtype=np.float32)
        records = {}
        for cohort in self.cohorts:
            for family in ('m1000', 'penalized_cox'):
                directory = core.cohort_input_directory('melanoma', cohort['dataset_id'], family)
                directory.mkdir(parents=True)
                for name in ('expression.npy', 'samples.csv', 'genes.json', 'preprocessing.json'):
                    path = directory / name
                    path.write_text(name)
                    records[str(path)] = core.record(path)
        stack.enter_context(patch.object(core, 'input_inventory', return_value=records))
        stack.enter_context(patch.object(shared_combat, 'inventory', return_value=self.cohorts))
        stack.enter_context(patch.object(shared_combat, 'load_task',
                                         return_value=(self.values, self.registry, self.genes)))
        self.correction = stack.enter_context(patch.object(shared_combat, 'combat', side_effect=self.fake_correction))
        self.job = {'task': 'melanoma', 'branch': 'external', 'family': 'm1000',
                    'route': 'direct', 'correction': 'combat_transductive'}

    def fake_correction(self, values, batches, directory, arm, genes):
        self.assertEqual(arm, 'combat_transductive')
        pd.testing.assert_frame_equal(batches, self.batch)
        self.assertEqual(genes, self.genes)
        directory.mkdir()
        corrected = values + np.float32(0.5)
        np.save(directory / 'corrected.npy', corrected)
        batches.to_csv(directory / 'batches.csv', index=False)
        manifest = {
            'engine': 'sva::ComBat', 'arm': arm, 'status': 'complete', 'sva_version': '3.54.0',
            'outcome_columns_read': False, 'heldout_expression_used_in_correction_fit': True,
            'heldout_combat_adjusted': True, 'n_samples': len(batches), 'n_batches': 2,
            'n_genes': len(genes),
            'identities': {
                'sample_id_sha256': shared_combat._line_hash(batches.sample_id),
                'batch_vector_sha256': shared_combat._line_hash(batches.dataset_id),
                'gene_order_sha256': shared_combat._line_hash(genes),
            },
        }
        audit = {'status': 'corrected', 'outcomes_used': False, 'heldout_expression_used': True,
                 'sample_ids': batches.sample_id.tolist(), 'missing_mask_restored': True,
                 'r_manifest': manifest}
        core.atomic_json(directory / 'audit.json', audit)
        core.atomic_json(directory / 'combat_manifest.json', manifest)
        for name in ('expression.csv', 'expression_combat.csv.gz', 'gene_variance_audit.csv',
                     'gene_imputation_medians.csv', 'batch_counts.csv', 'R.out', 'R.err'):
            (directory / name).write_text('')
        return corrected, audit

    def test_publishes_once_and_reuses_authenticated_receipt(self):
        self.assertEqual(shared_combat.completion_path(0),
                         self.root / 'combat/melanoma/m1000/complete.json')
        self.assertEqual(shared_combat.completion_path(7),
                         self.root / 'combat/colon/native/complete.json')
        marker = shared_combat.prepare_index(0)
        snapshot = marker.read_bytes()
        self.assertEqual(shared_combat.prepare_index(0), marker)
        self.assertEqual(shared_combat.verify_job(self.job), marker)
        self.assertEqual(marker.read_bytes(), snapshot)
        self.assertEqual(self.correction.call_count, 1)
        self.assertFalse((marker.parent / 'expression.csv').exists())
        r = core.read_json(marker)
        self.assertFalse(r['inputs']['outcomes_used'])
        self.assertEqual(r['inputs']['batch_counts'], {'tcga_skcm': 2, 'other': 2})
        self.assertNotIn('clinical.csv', str(r['inputs']['source_records']))
        self.assertIn(str(marker.relative_to(self.package)), core.record(marker)['path'])

    def test_shared_native_cache_is_used_by_all_baselines(self):
        marker = shared_combat.prepare_index(1)
        for family in ('penalized_cox', 'bulkformer', 'bulkrnabert'):
            job = {**self.job, 'family': family, 'route': 'native_source_coordinate'}
            self.assertEqual(shared_combat.verify_job(job), marker)
        self.assertEqual(self.correction.call_count, 1)

    def test_provider_reads_authenticated_rows_once_and_records_identity(self):
        marker = shared_combat.prepare_index(0)
        subset = self.registry.iloc[[3, 0, 2]]
        encoder = Mock()
        encoder.extract.side_effect = lambda a, ids, path, context: {'features': a}
        provider = shared_combat.feature_provider(self.values[[3, 0, 2]], subset, self.job,
                                                  encoder, self.root / 'features', self.genes)
        train, target, audit, temporary = provider.pair(['T1'], ['E1', 'E2'], 'first')
        np.testing.assert_allclose(train['features'], self.values[[0]] + np.float32(0.5))
        np.testing.assert_allclose(target['features'], self.values[[2, 3]] + np.float32(0.5))
        provider.pair(['E2'], ['T1'], 'second')
        self.assertEqual(encoder.extract.call_count, 1)
        self.assertEqual(self.correction.call_count, 1)
        self.assertEqual(temporary, [])
        self.assertEqual(audit['shared_combat_receipt'], core.record(marker))
        self.assertTrue(audit['heldout_expression_used'])
        self.assertFalse(audit['outcomes_used'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            provider.pair(['T1'], ['T1'], 'bad')

    def test_missing_corrupt_and_wrong_inputs_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'Missing pooled ComBat cache'):
            shared_combat.verify_job(self.job)
        marker = shared_combat.prepare_index(0)
        with self.assertRaisesRegex(ValueError, 'expected panel'):
            shared_combat.verify_job({**self.job, 'route': 'pseudo_tpm'})
        with self.assertRaisesRegex(RuntimeError, 'gene order differs'):
            shared_combat.corrected_values(self.job, self.registry, list(reversed(self.genes)))
        with self.assertRaisesRegex(RuntimeError, 'wrong sample or batch'):
            shared_combat.corrected_values(self.job, self.registry.assign(dataset_id='wrong'), self.genes)
        np.save(marker.parent / 'corrected.npy', self.values)
        with self.assertRaisesRegex(RuntimeError, 'artifact identity changed'):
            shared_combat.verify_job(self.job)
        self.assertEqual(self.correction.call_count, 1)

    def test_output_identity_binds_correction_and_preserves_plain_arm(self):
        plain = {**self.job, 'correction': 'none'}
        simple = {'code': core.code_identity(), 'job': plain}
        simple.update({name: core.sha256(self.root / 'provenance' / (name + '.json'))
                       for name in ('staging', 'prepared', 'encoders')})
        self.assertEqual(core.job_identity(plain), core.digest(simple))
        marker = shared_combat.prepare_index(0)
        expected = core.digest({**simple, 'job': self.job, 'shared_combat_receipt': core.sha256(marker)})
        self.assertEqual(core.job_identity(self.job), expected)

    def test_invalid_missingness_does_not_publish_a_cache(self):
        def bad_output(*args):
            values, audit = self.fake_correction(*args)
            values[0, 2] = 0.0
            return values, audit

        self.correction.side_effect = bad_output
        with self.assertRaisesRegex(RuntimeError, 'missing-value mask'):
            shared_combat.prepare_index(0)
        self.assertFalse(shared_combat.completion_path(0).exists())


if __name__ == '__main__':
    unittest.main()
