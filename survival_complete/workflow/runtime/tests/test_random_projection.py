"""Regression checks for the fixed projection and reusable training artifacts."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from common import core, random_projection as rp, random_projection_design as design, training
from scripts.run_random_projection import check_prediction_replay, jobs, numerical_parity


class RandomProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_contraction_matches_explicit_tokens_and_gradients(self):
        numerical_parity()
        projection = rp.draw_projection(13)
        np.testing.assert_array_equal(projection, rp.draw_projection(13))
        np.testing.assert_allclose(np.sqrt((projection ** 2).mean(axis=1)), 1.0, atol=1e-7)

    def test_training_scaler_handles_missing_constant_and_unseen_genes(self):
        train = np.array([[1, 2, np.nan, 3], [3, 2, np.nan, np.nan], [np.nan, 2, np.nan, np.nan]])
        valid = np.array([[6, 900, 90, 63], [np.nan, 2, np.nan, 3]])
        scaler = rp.fit_scaler(train)
        np.testing.assert_array_equal(scaler['observed'], [2, 3, 0, 1])
        np.testing.assert_array_equal(scaler['active'], [True, False, False, False])
        np.testing.assert_array_equal(rp.standardize(train, scaler)[:, 0], [-1, 1, 0])
        np.testing.assert_array_equal(rp.standardize(valid, scaler), [[4, 0, 0, 0], [0, 0, 0, 0]])

    def test_schedule_excludes_unrequested_views(self):
        rows = jobs()
        self.assertEqual(len(rows), 47)
        self.assertEqual(set(row['view'] for row in rows), set(design.VIEWS))
        self.assertTrue(all(row['route'] == 'direct' and row['branch'] in ('lodo', 'external') for row in rows))

    def test_rank_selection_saves_and_replays_head_with_scaler(self):
        rng = np.random.default_rng(35)
        train_n, test_n, width = 30, 6, 7
        sample_ids = [f'sample_{i}' for i in range(train_n + test_n)]
        dataset = ['TCGA_BRCA'] * train_n + ['METABRIC'] * test_n
        labels = pd.DataFrame({'sample_id': sample_ids, 'patient_id': sample_ids, 'time': rng.permutation(36) + 1,
                               'event': np.tile([1, 0, 1], 12), 'dataset_id': dataset, 'lodo_group_id': dataset})
        values = rng.standard_normal((train_n + test_n, width)).astype(np.float32)
        values[:, 0] = np.nan
        gene_projection = rp.draw_projection(width)
        job = next(job for job in jobs() if job['view'] == 'breast' and job['correction'] == 'none')
        with tempfile.TemporaryDirectory(dir=core.ROOT) as directory:
            root = Path(directory)
            provider = rp.ExpressionProvider(values, labels[['sample_id', 'dataset_id']], list(range(width)),
                                             job, {}, root / 'features', {'sha256': 'projection-fixture'})
            train, test = labels.iloc[:train_n], labels.iloc[train_n:]
            training.fit_unit(job, train, test.sample_id.tolist(), provider, root / 'fits', 'synthetic', 'cpu',
                              gene_projection=gene_projection)
            head = root / 'fits/bilinear'
            check_prediction_replay(job, provider, gene_projection, train, test, head)
            self.assertEqual(len(list((root / 'features').glob('*/scaler.npz'))), 6)
            self.assertEqual(len(core.read_json(head / 'selection_trials.json')), 10)
            self.assertEqual(core.read_json(head / 'fit_meta.json')['final_epochs'], 18)


if __name__ == '__main__':
    unittest.main()
