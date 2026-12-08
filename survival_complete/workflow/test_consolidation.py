"""Small isolated relocation/rollback fixtures; no real migration or scheduler calls."""
from pathlib import Path
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidate
import release


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='.consolidation_test_', dir=Path(__file__).resolve().parent)
        self.root = Path(self.tmp.name) / 'final_repo/M1000/survival_complete'
        (self.root / 'workflow').mkdir(parents=True)
        self.paths = release.Paths(self.root)
        self.package = self.root.parent

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, relative, text='data'):
        path = self.package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def json(self, relative, value):
        return self.write(relative, json.dumps(value, sort_keys=True))

    def test_longest_prefix_mapping_does_not_chain_into_collision_archive(self):
        mappings = [{'old': 'old', 'new': 'survival_complete/archive/raw'},
                    {'old': 'old/task/outputs/job', 'new': 'survival_complete/task/outputs/job'},
                    {'old': 'survival_complete/task/outputs/job', 'new': 'survival_complete/archive/original/job'}]
        resolver = release.Paths(self.root, mappings)
        self.assertEqual(resolver.resolve('old/task/outputs/job/complete.json'),
                         self.root / 'task/outputs/job/complete.json')
        self.assertEqual(resolver.resolve('survival_complete/task/outputs/job/complete.json'),
                         self.root / 'archive/original/job/complete.json')
        self.assertEqual(resolver.resolve('old/task/outputs/job2/file'),
                         self.root / 'archive/raw/task/outputs/job2/file')

    def test_boundary_rejects_traversal_and_execution_symlink(self):
        with self.assertRaises(ValueError):
            self.paths.resolve('../../../../outside')
        target = self.write('data.txt')
        link = self.root / 'linked'
        link.symlink_to(target)
        with self.assertRaisesRegex(RuntimeError, 'Symlink'):
            self.paths.safe(link)

    def test_original_code_identity_survives_relocation_with_old_keys(self):
        logical = 'old_run'
        self.write(logical + '/common/core.py', "def code_identity():\n    for name in ('common', 'vendor', 'scripts', 'slurm'):\n        pass\n")
        self.json(logical + '/config/jobs.json', [])
        for name in ('staging', 'prepared', 'encoders'):
            self.json(logical + '/provenance/' + name + '.json', {'files': []})
        records = [self.paths.record(p) for p in release.code_files(self.package / logical, self.package)]
        code = release.digest({r['path']: r['sha256'] for r in records})
        origin = release.capture_origin(self.paths, logical, code)
        archive = self.root / 'archive/old'
        archive.parent.mkdir()
        (self.package / logical).rename(archive)
        resolver = release.Paths(self.root, [{'old': logical, 'new': 'survival_complete/archive/old'}])
        release.verify_origins(release.Checker(resolver), {'old': origin})
        (archive / 'common/extra.py').write_text('unexpected code')
        with self.assertRaisesRegex(RuntimeError, 'inventory'):
            release.verify_origins(release.Checker(resolver), {'old': origin})

    def test_recursive_receipts_check_child_hash_and_header(self):
        data = self.write('survival_complete/outputs/head.bin', 'trained head')
        code = 'a' * 64
        child = self.json('survival_complete/outputs/fit/complete.json', {
            'status': 'complete', 'identity': 'b' * 64, 'code_identity': code,
            'artifacts': [self.paths.record(data)]})
        unit = self.json('survival_complete/outputs/complete.json', {
            'status': 'complete', 'identity': 'c' * 64, 'code_identity': code,
            'artifacts': [self.paths.record(child)]})
        checker = release.Checker(self.paths)
        checker.marker(self.paths.logical(unit), code, 'c' * 64)
        self.assertEqual(len(checker.markers), 2)
        data.write_text('modified head')
        with self.assertRaises(RuntimeError):
            release.Checker(self.paths).marker(self.paths.logical(unit), code)
        with self.assertRaisesRegex(RuntimeError, 'header/identity'):
            release.Checker(self.paths).marker(self.paths.logical(unit), 'd' * 64)

    def test_full_hash_opt_in_does_not_hash_large_training_arrays_by_default(self):
        data = self.write('survival_complete/large.npy', 'original')
        record = self.paths.record(data)
        data.write_text('tampered')
        with patch.object(release, 'SMALL_BYTES', 1):
            checker = release.Checker(self.paths)
            checker.record(record)
            self.assertEqual(len(checker.unhashed), 1)
            with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                release.Checker(self.paths, full=True).record(record)
            with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                checker.record(record, force=True)

    def test_journal_rolls_back_renames_in_reverse_without_deleting_files(self):
        original = self.write('source/original.txt', 'historical bytes')
        transaction = self.root / 'workflow/.transactions/fixture'
        transaction.mkdir(parents=True)
        journal = consolidate.Journal(self.paths, transaction)
        first = self.root / 'archive/original.txt'
        final = self.root / 'canonical/original.txt'
        journal.move(original, first)
        journal.move(first, final)
        consolidate.rollback(transaction, self.root)
        consolidate.rollback(transaction, self.root)
        self.assertEqual(original.read_text(), 'historical bytes')
        self.assertFalse(final.exists())
        self.assertEqual(release.read_json(transaction / 'journal.json')['status'], 'rolled_back')

    def test_declared_browse_links_are_relative_accepted_and_not_dereferenced(self):
        directory = self.root / 'melanoma/outputs/job'
        directory.mkdir(parents=True)
        link = self.root / 'melanoma/outputs/by_cohort/cohort/m1000_epoch0'
        link.parent.mkdir(parents=True)
        target = '../../job'
        link.symlink_to(target)
        manifest = {'units': [{'directory': self.paths.logical(directory)}], 'browse': {'links': [
            {'path': str(link.relative_to(self.root)), 'target': target,
             'canonical_target': self.paths.logical(directory)}]}}
        release.verify_browse_links(self.paths, manifest)
        transaction = self.root / 'workflow/.transactions/link_fixture'
        transaction.mkdir(parents=True)
        journal = consolidate.Journal(self.paths, transaction)
        journal.move(link, transaction / 'saved_link', link=True)
        consolidate.rollback(transaction, self.root)
        self.assertEqual(os.readlink(link), target)
        manifest['browse']['links'][0]['target'] = '/outside'
        with self.assertRaisesRegex(RuntimeError, 'relative'):
            release.verify_browse_links(self.paths, manifest)

    def test_staging_only_accepts_result_paths(self):
        for name in ['local_study/README.md', 'common/new.py', 'config/jobs.json',
                     'provenance/prepared.json', 'tcga/outputs/job/file', '../outside']:
            self.assertFalse(consolidate.allowed_asset(Path(name)), name)
        for name in ['README.md', 'index.html', 'tcga/BRCA/index.html', 'reports/metrics.csv',
                     'tcga/outputs/by_cancer/BRCA/metrics.csv', 'melanoma/outputs/by_cohort/C/predictions.csv.gz']:
            self.assertTrue(consolidate.allowed_asset(Path(name)), name)
        link = Path('tcga/outputs/by_cancer/BRCA/m1000_epoch0')
        self.assertFalse(consolidate.allowed_asset(link))
        self.assertTrue(consolidate.allowed_asset(link, {str(link)}))

    def test_browse_allows_exact_historical_files_and_external_score_directory(self):
        directory = self.root / 'breast/outputs/job'
        score = directory / 'scores/pseudo_tpm'
        score.mkdir(parents=True)
        historical = self.write('survival_complete/tcga/baselines/penalized_cox/historical/glmnet_cox_results/BRCA_glmnet_cox_predictions.csv')
        links = []
        for relative, target in [('breast/outputs/by_cohort/EXTERNAL/models/none/pseudo_tpm/m1000_epoch0', score),
                                 ('tcga/outputs/by_cancer/BRCA/historical_glmnet_cox_alpha001.csv', historical)]:
            link = self.root / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            text = os.path.relpath(target, link.parent)
            link.symlink_to(text)
            links.append({'path': relative, 'target': text, 'canonical_target': self.paths.logical(target)})
        manifest = {'units': [
            {'directory': self.paths.logical(directory), 'job': {'family': 'm1000', 'branch': 'external', 'heads': ['bilinear']}},
            {'directory': 'survival_complete/tcga/outputs/tcga_job', 'job': {'branch': 'tcga', 'cancer': 'BRCA'}}],
            'browse': {'links': links}}
        release.verify_browse_links(self.paths, manifest)
        manifest['browse']['links'][1]['canonical_target'] = self.paths.logical(historical).replace('BRCA_', 'OTHER_')
        with self.assertRaisesRegex(RuntimeError, 'accepted canonical'):
            release.verify_browse_links(self.paths, manifest)

    def test_coverage_rebase_changes_only_fit_directory(self):
        source = self.root / 'coverage.csv'
        rows = [{'job_id': 'job', 'head': 'cox', 'fold': '0', 'source_run': 'old',
                 'fit_directory': 'old/melanoma/outputs/job/fits/cox'} for _ in range(1644)]
        with source.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        destination = self.root / 'rebased.csv'
        consolidate.rebase_coverage(source, destination, [{'job': {'job_id': 'job'},
            'old_directory': 'old/melanoma/outputs/job', 'directory': 'survival_complete/melanoma/outputs/job'}])
        _, actual = release.read_csv(destination)
        self.assertEqual(actual[0], {**rows[0], 'fit_directory': 'survival_complete/melanoma/outputs/job/fits/cox'})


if __name__ == '__main__':
    unittest.main()
