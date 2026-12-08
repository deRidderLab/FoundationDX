"""Lightweight checks for the fixed Coxnet workflow."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import benchmark
import coxnet_design

sys.path.insert(0, str(benchmark.WORKFLOW / 'runtime'))
from common import coxnet_model
from vendor.preprocessing import FoldRawPreprocessor


class FixedCoxnetTests(unittest.TestCase):
    @unittest.skipUnless((benchmark.WORKFLOW / 'config/jobs.json').is_file(), 'requires the protected job roster')
    def test_schedule_and_cpu_dependencies(self):
        jobs, settings = benchmark.template_inputs(coxnet_design.DESIGN)
        stages = benchmark.stages(jobs, settings)
        self.assertEqual(len(jobs), 172)
        self.assertEqual([stage.name for stage in stages],
                         ['coxnet_prepare', 'coxnet_pilots', 'coxnet_fits', 'coxnet_collect'])
        self.assertEqual([(len(stage.indices), stage.concurrent) for stage in stages[1:3]], [(4, 4), (168, 50)])
        self.assertEqual(sorted(stages[1].indices + stages[2].indices), list(range(len(jobs))))
        self.assertEqual(stages[2].depends, ('coxnet_pilots',))
        for stage in stages:
            self.assertEqual(stage.partition, 'cpu')
            self.assertIsNone(stage.profile)
        resumed = benchmark.stages(jobs, {**settings, 'raw_concurrency': 20}, [stages[2].indices[0]])
        self.assertEqual([stage.name for stage in resumed], ['coxnet_prepare', 'coxnet_fits', 'coxnet_collect'])
        self.assertEqual(resumed[1].depends, ('coxnet_prepare',))
        self.assertEqual(resumed[1].concurrent, 50)

    def test_breslow_score_matches_tied_time_likelihood(self):
        values = np.array([[0.1, -0.3], [1., 2.], [-1., 1.], [2., -1.], [3., 1.]])
        time = np.array([0., 1., 1., 4., 4.])
        event = np.array([True, False, True, True, True])
        beta = np.array([0.2, -0.1])

        def log_likelihood(coefficients):
            eta = values @ coefficients
            return sum(eta[i] - np.log(np.exp(eta[time >= time[i]]).sum())
                       for i in np.flatnonzero(event)) / len(time)

        steps = np.eye(values.shape[1]) * 1e-5
        expected = np.array([(log_likelihood(beta + step) - log_likelihood(beta - step)) / 2e-5 for step in steps])
        np.testing.assert_allclose(coxnet_model.breslow_score(values, time, event, beta), expected, atol=1e-9)

    def test_fixed_alpha_retry_and_float32_replay(self):
        rng = np.random.default_rng(9121)
        raw = rng.normal(size=(73, 9)).astype(np.float32)
        signal = raw[:, 0].copy()
        raw[::7, 2] = np.nan
        raw[:, 8] = 1.
        time = np.maximum(0., np.round(4. - 3. * signal + rng.normal(size=len(raw))))
        event = rng.random(len(raw)) < .78
        preprocessor = FoldRawPreprocessor().fit(raw[:65])
        training = preprocessor.transform(raw[:65])
        settings = {**coxnet_design.RECIPE, 'max_iter': 1}
        model, audit = coxnet_model.fit(training, time[:65], event[:65], settings)
        self.assertEqual(len(audit['attempts']), 2)
        self.assertAlmostEqual(audit['alpha'] / audit['alpha_max'], 0.1, places=12)
        self.assertGreater(model.coef_[0, 1], 0.)
        self.assertEqual(len(preprocessor.selected_indices), 8)
        scaler = preprocessor.scaler
        with tempfile.TemporaryDirectory(dir=benchmark.WORKFLOW) as temp:
            artifact = Path(temp) / 'head.npz'
            np.savez_compressed(artifact, indices=preprocessor.selected_indices, medians=preprocessor.medians,
                                mean=scaler.mean_, scale=scaler.scale_, coefficients=model.coef_[:, 1],
                                offset=model.offset_[1])
            expected = model.predict(preprocessor.transform(raw[65:]), alpha=audit['alpha'])
            np.testing.assert_allclose(coxnet_model.replay(raw[65:], artifact), expected, rtol=1e-10, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
