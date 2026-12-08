"""Regression checks for staged transfer views and authenticated comparisons."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME / 'scripts'))
sys.path.insert(0, str(RUNTIME))
import publish_transfer as publication
import verify_release
from common import core


def example(correction, risk=0.5):
    cell = {'task': 'melanoma', 'cohort': 'external_site', 'model': 'm1000_epoch0_bilinear',
            'route': 'direct', 'endpoint': 'OS', 'time_unit': 'months', 'branch': 'external',
            'family': 'm1000', 'state': 'epoch0', 'head': 'bilinear', 'correction': correction}
    metrics = pd.DataFrame([{**cell, 'policy': 'fixed', 'horizon': 10, 'n_patients': 2, 'n_events': 1,
                             'n_cases': 1, 'n_future_controls': 1, 'cindex': risk, 'estimate': risk,
                             'status': 'ok'}])
    predictions = pd.DataFrame([{**cell, 'sample_id': f's{index}', 'patient_id': f'p{index}',
                                 'time': time, 'risk': risk * index, 'event': event, 'fold': 0,
                                 'source_run': 'example', 'source_job_id': correction,
                                 'source_completion_sha256': 'marker', 'source_code_identity': 'code',
                                 'source_job_identity': 'job', 'input_correction': correction,
                                 'head_sha256': 'weights'}
                                for index, time, event in [(0, 5., 1), (1, 15., 0)]])
    return metrics, predictions


class TransferCollectionTests(unittest.TestCase):
    def test_comparisons_match_patients_and_endpoints(self):
        control, reference = example('none', 0.4)
        corrected, predictions = example('combat_transductive', 0.6)
        tied = publication.compare_arms(control, corrected, reference, predictions.iloc[::-1])
        self.assertEqual(len(tied), 1)
        self.assertAlmostEqual(tied.delta_cindex.iloc[0], 0.2)
        self.assertEqual(tied.source_job_id_none.iloc[0], 'none')
        for field, changed in [('patient_id', 'distinct'), ('event', 0), ('endpoint', 'PFS')]:
            bad = predictions.copy()
            bad.loc[0, field] = changed
            with self.assertRaises(AssertionError):
                publication.compare_arms(control, corrected, reference, bad)

    def test_transfer_cells_use_direct_and_native_routes(self):
        jobs = [
            {'task': 'melanoma', 'branch': 'external', 'family': 'm1000', 'state': 'epoch0',
             'heads': ['bilinear'], 'external_datasets': ['site1', 'site2'], 'route': 'direct',
             'correction': 'combat_transductive'},
            {'task': 'melanoma', 'branch': 'external', 'family': 'penalized_cox',
             'heads': ['cox', 'cox_bic'], 'external_datasets': ['site1', 'site2'],
             'route': 'native_source_coordinate', 'correction': 'none'},
        ]
        with patch.object(verify_release, 'config', return_value={'design': 'tcga-external'}):
            keys = verify_release.expected_cells(jobs)
        self.assertEqual(len(keys), 6)
        self.assertEqual({key[3] for key in keys}, {'direct', 'native_source_coordinate'})

    def test_atomic_publication_reuses_matching_trees_and_checks_links(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            package = Path(temporary)
            shared = package / 'survival_complete'
            run = shared / 'runs/example'
            plots = run / 'melanoma/plots'
            source_results = run / 'melanoma/results'
            output = run / 'melanoma/outputs/none'
            directory = output / 'fits/bilinear'
            for path in (plots, source_results, directory):
                path.mkdir(parents=True)
            (plots / 'figure.png').write_bytes(b'figure')
            (plots / 'figure.pdf').write_bytes(b'figure')
            receipt = run / 'verified.json'
            receipt.write_text('{}\n')
            marker = output / 'complete.json'
            marker.write_text('{}\n')
            marker_hash = core.sha256(marker)
            metrics, predictions = example('none')
            predictions['source_completion_sha256'] = marker_hash
            predictions[['sample_id', 'risk', 'fold']].to_csv(directory / 'predictions.csv', index=False)
            predictions.to_csv(source_results / 'predictions.csv.gz', index=False)
            metrics.to_csv(source_results / 'metrics.csv', index=False)
            job = {'task': 'melanoma', 'job_id': 'none', 'training_dataset': 'TCGA_SKCM',
                   'external_datasets': ['external_site'], 'family': 'm1000', 'state': 'epoch0',
                   'correction': 'none', 'route': 'direct'}
            fits = pd.DataFrame([{'job_id': 'none', 'head': 'bilinear', 'task': 'melanoma',
                                  'fit_directory': str(directory.relative_to(package)),
                                  'source_completion_sha256': marker_hash,
                                  'training_n': 20, 'training_events': 4, 'test_n': 2}])
            with (patch.multiple(core, ROOT=run, SHARED=shared, PACKAGE=package),
                  patch.object(publication, 'DESTINATIONS', {'melanoma': 'melanoma_oneModel'})):
                arguments = ([job], fits, metrics, predictions, metrics, receipt, {})
                first = publication.publish(*arguments)
                self.assertEqual(publication.publish(*arguments), first)
                task = shared / 'melanoma_oneModel'
                link = task / 'outputs/by_cohort/external_site/models/none/direct/m1000_epoch0'
                self.assertEqual(link.resolve(), output)
                self.assertFalse(os.path.isabs(os.readlink(link)))
                index = pd.read_csv(task / 'outputs/by_cohort/external_site/fit_index.csv')
                self.assertEqual(index.fit_directory.iloc[0], str(directory.relative_to(package)))
                link.unlink()
                link.symlink_to('wrong')
                with self.assertRaisesRegex(RuntimeError, 'link changed'):
                    publication.publish(*arguments)


if __name__ == '__main__':
    unittest.main()
