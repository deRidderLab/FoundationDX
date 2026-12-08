"""Regression tests for the physical LODO layout and its legacy receipts."""

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import lodo_layout as layout
import release


class LodoLayoutTests(unittest.TestCase):
    def test_projection_retains_legacy_identity_and_precedence(self):
        root = layout.ROOT
        old = 'survival_complete/melanoma/outputs'
        promoted = 'survival_complete_glmnet_v3/melanoma/outputs/promo'
        archived_l2 = 'survival_complete/archive/executions/original/melanoma/outputs/promo'
        physical = 'survival_complete/melanoma_lodo/outputs/promo'
        original_unit = {'old_directory': promoted, 'directory': old + '/promo',
                         'source_job_identity': 'original-job-hash', 'job': {'task': 'melanoma'}}
        old_index = {'path': 'survival_complete/index.html', 'bytes': 6, 'sha256': 'original-index-hash'}
        archived_index = 'survival_complete/archive/layouts/test/index.html'
        manifest = {
            'relocations': [{'old': promoted, 'new': old + '/promo'},
                            {'old': old + '/promo', 'new': archived_l2}],
            'units': [original_unit],
            'publication_files': [old_index],
            'published_files': [{'destination': old_index, 'source': {'path': 'history/index.html'}}],
            'browse': {'links': [{'path': 'melanoma/outputs/by_cohort/one/model'},
                                 {'path': 'tcga/outputs/by_cancer/one/model'}]},
        }
        attestation = {'consolidation_manifest_sha256': 'original-manifest-hash', 'files': [old_index]}
        replacements = [{'original': old_index, 'archived': {'path': archived_index}}]
        projected, document = layout.project_release(root.name, manifest, attestation, replacements)
        paths = release.Paths(root, projected['relocations'])

        self.assertEqual(paths.resolve(promoted), paths.package / physical)
        self.assertEqual(paths.resolve(old + '/promo'), paths.package / archived_l2)
        self.assertEqual(paths.resolve(old + '/different'), paths.package / Path(physical).parent / 'different')
        self.assertEqual(projected['units'][0], {**original_unit, 'directory': physical})
        self.assertEqual(manifest['units'][0]['directory'], old + '/promo')
        self.assertEqual(projected['published_files'][0]['source'], manifest['published_files'][0]['source'])
        self.assertEqual(document['files'], [{**old_index, 'path': archived_index}])
        self.assertEqual(document['consolidation_manifest_sha256'], attestation['consolidation_manifest_sha256'])
        self.assertEqual(attestation['files'], [old_index])
        self.assertEqual(projected['browse']['links'], [{'path': 'tcga/outputs/by_cancer/one/model'}])

    def test_rebase_only_canonical_paths(self):
        prefix = 'survival_complete/melanoma/outputs/fit'
        data = ('job_directory,fit_directory,prediction_file,scientific_task,score,note\n'
                f'{prefix},{prefix}/fit,{prefix}/preds.csv,melanoma,0.80,{prefix}\n').encode()
        path = Path('melanoma/outputs/by_cohort/cohort/fit_index.csv')
        output = layout.render(path, data, 'survival_complete').decode()
        row = next(csv.DictReader(io.StringIO(output)))
        self.assertEqual(row['job_directory'], prefix.replace('/melanoma/', '/melanoma_lodo/'))
        self.assertEqual(row['fit_directory'], row['job_directory'] + '/fit')
        self.assertEqual(row['prediction_file'], row['job_directory'] + '/preds.csv')
        self.assertEqual((row['scientific_task'], row['score'], row['note']), ('melanoma', '0.80', prefix))

    def test_split_registry_requires_exactly_the_four_lodo_paths(self):
        root_name = 'survival_complete'
        external = '../../foundationDX_d64/tcga_survival/BLCA/outcomes.csv'
        records = [{'path': path, 'sha256': 'unchanged', 'bytes': 21}
                   for path in sorted(layout.split_paths(root_name) | {external})]
        data = {'schema': 'input', 'files': records}
        rebased = layout.rebase_inputs(json.dumps(data), root_name)
        expected = [{**record, 'path': layout.package_path(record['path'], root_name)} for record in records]
        self.assertEqual(rebased, {**data, 'files': expected})
        self.assertEqual(sum(a['path'] != b['path'] for a, b in zip(records, rebased['files'])), 4)
        with self.assertRaisesRegex(RuntimeError, 'exactly the four'):
            layout.rebase_inputs(json.dumps({'files': records[:-1]}), root_name)

    def test_moved_link_rejects_an_undeclared_alias(self):
        with tempfile.TemporaryDirectory(dir=layout.ROOT / 'workflow') as temporary:
            root = Path(temporary) / 'final_repo/M1000/survival_complete'
            job = root / 'melanoma_lodo/outputs/job'
            job.mkdir(parents=True)
            directory = root / 'melanoma_lodo/outputs/by_cohort/cohort'
            directory.mkdir(parents=True)
            (directory / 'model').symlink_to('../../job', target_is_directory=True)
            manifest = {'browse': {'links': [{
                'path': 'melanoma/outputs/by_cohort/cohort/model',
                'target': '../../job',
                'canonical_target': 'survival_complete/melanoma/outputs/job',
            }]}}
            projected = {'units': [{'directory': 'survival_complete/melanoma_lodo/outputs/job'}]}
            paths = release.Paths(root)
            layout.verify_moved_links(paths, manifest, projected)
            (directory / 'unexpected').symlink_to('../../job', target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, 'inventory differs'):
                layout.verify_moved_links(paths, manifest, projected)


if __name__ == '__main__':
    unittest.main()
