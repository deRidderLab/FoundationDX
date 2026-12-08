"""Small synthetic tests for the production head and resume code."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))

import fit_m1000
from common import file_sha256, write_json
from protocol import HEADS, RECEIPT, config, fold_split, read_csv, save_receipt, validate_predictions


class TestMutationArtifacts(unittest.TestCase):
    def setUp(self) -> None:
        check_root = PACKAGE / "state/checks"
        check_root.mkdir(parents=True, exist_ok=True)
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="unit.", dir=check_root))
        self.root = Path(directory)
        self.cfg = config()
        self.cfg["attention_head"].update(epochs=2, batch_size=4)
        self.cfg["bilinear_head"].update(inner_epochs=1, final_epochs=1, param_grid=[{"rank": 2, "lr": 0.0003}])
        self.cfg["dual_pca_logreg"].update(components=[2, 3], chunk_features=17)
        self.cfg["runtime"]["head_inference_batch_size"] = 3
        self.task = pd.Series({"task_id": "SYNTH__DRIVER", "cancer": "SYNTH", "target": "DRIVER"})
        self.rows = pd.DataFrame(
            {
                "task_id": self.task.task_id,
                "cancer": self.task.cancer,
                "fold": [1] * 12 + [2] * 12,
                "patient_id": [f"patient_{index:02}" for index in range(24)],
                "y": [0, 1] * 12,
            }
        )
        rng = np.random.default_rng(17)
        self.tokens = rng.normal(size=(24, 8, 5)).astype(np.float16)

    def test_all_heads_fit_and_validate(self) -> None:
        train, test = fold_split(self.rows, 1)
        for head in HEADS:
            with self.subTest(head=head):
                identity = fit_m1000.head_identity(self.task, 1, head, train, test, "run", "cache")
                destination = self.root / head
                features = self.tokens.astype(np.float32).mean(axis=1) if head in fit_m1000.POOLED else self.tokens
                fit_m1000.compute(destination, identity, features[12:], features[:12], train, test, self.task, self.cfg)
                metrics, predictions = fit_m1000.read_completed_head(destination, identity, train, test)
                self.assertEqual(metrics["n_test"], 12)
                self.assertEqual(len(predictions), 12)

    def test_completed_task_skips_device_setup_and_fitting(self) -> None:
        cache = self.root / "cache"
        cache.mkdir()
        ids = self.rows.patient_id.tolist()
        cache_identity = {"fixture": "local"}
        write_json(cache / "patients.json", ids)
        features = self.tokens.astype(np.float32).mean(axis=1)
        np.save(cache / "pma_native.npy", features, allow_pickle=False)
        save_receipt(cache, cache_identity)
        cache_sha = file_sha256(cache / RECEIPT)
        output = self.root / "heads"
        for fold in (1, 2):
            train, test = fold_split(self.rows, fold)
            identity = fit_m1000.head_identity(self.task, fold, "pma_native", train, test, "run", cache_sha)
            dest = output / f"fold_{fold}"
            lookup = {pid: index for index, pid in enumerate(ids)}
            fit_m1000.compute(
                dest,
                identity,
                features[[lookup[pid] for pid in train.patient_id]],
                features[[lookup[pid] for pid in test.patient_id]],
                train, test, self.task, self.cfg,
            )
        before = {path: path.stat().st_mtime_ns for path in output.rglob("*") if path.is_file()}
        with patch.multiple(
            fit_m1000,
            HEADS=("pma_native",),
            config=lambda: self.cfg,
            run_identity=lambda: {"signature": "run"},
            panel_and_folds=lambda: (pd.DataFrame([self.task]), self.rows),
            cache_directory=lambda cancer: cache,
            cache_identity=lambda cancer, ids, run: cache_identity,
            head_directory=lambda task, fold, head: output / f"fold_{fold}",
        ), patch.object(fit_m1000, "require_gpu") as setup, patch.object(fit_m1000, "compute") as fit:
            fit_m1000.fit_task(0)
            setup.assert_not_called()
            fit.assert_not_called()
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in before})

    def test_changed_label_and_probability_are_rejected(self) -> None:
        train, test = fold_split(self.rows, 1)
        identity = fit_m1000.head_identity(self.task, 1, "mean", train, test, "run", "cache")
        destination = self.root / "mean"
        features = self.tokens.astype(np.float32).mean(axis=1)
        fit_m1000.compute(destination, identity, features[12:], features[:12], train, test, self.task, self.cfg)
        prediction_file = destination / "test_predictions.csv"
        predictions = read_csv(prediction_file)
        changed = predictions.copy()
        changed.loc[0, "y"] = 1 - changed.loc[0, "y"]
        with self.assertRaisesRegex(ValueError, "patients or labels"):
            validate_predictions(changed, test, "altered label")
        predictions.loc[0, "probability"] = (1 + predictions.loc[0, "probability"]) / 2
        predictions.to_csv(prediction_file, index=False)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            fit_m1000.read_completed_head(destination, identity, train, test)


if __name__ == "__main__":
    unittest.main()
