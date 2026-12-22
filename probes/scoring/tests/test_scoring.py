"""Bounded CPU coverage for retained math, checkpoint selection, and replay."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

PROBE_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROBE_ROOT), str(PROBE_ROOT / "shared")]

from scoring import contract, run
from scoring.runtime import load_adapter, historical_runtime


class TinyAdapter:
    device = torch.device("cpu")
    loss = "expression"
    alignment = "centroid"
    model = SimpleNamespace(loss_config={"auxiliary_weight": 1.0, "pooled_weight": 0.0})

    def __init__(self):
        self.backbone = self

    def encode_tokens(self, x, ids=None):
        gene = torch.arange(x.shape[1], dtype=x.dtype)[None].expand_as(x)
        return torch.stack([x, torch.cos(gene * .3), torch.sin(gene * .3)], dim=-1)

    def encode(self, x, ids, batch_size, target=False):
        return x[:, ids].mean(1)[:, None, None], None, None

    def decode(self, slots, ids, backbone):
        return slots[:, 0].expand_as(ids)

    def fingerprint(self, full=False):
        return "tiny-frozen-expression-model"


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix=".probe-fixture-", dir=contract.WORKSPACE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = contract.PaperSource()

    def code(self, study, probes):
        logical = set(contract.BASE_CODE)
        if study == "comparisons":
            logical.update(contract.COMPARISON_CODE)
        logical.update(key for probe in probes for key in contract.PROBE_CODE[probe])
        return {key: contract.source_record(self.source, key) for key in sorted(logical)}

    def test_registered_checkpoints_and_omitted_matrices(self):
        for study, count in (("trajectory", 10), ("comparisons", 84)):
            _, checkpoints, _ = contract.selected_checkpoints(study, [], [], self.source)
            self.assertEqual(len(checkpoints), count)
        with self.assertRaisesRegex(FileNotFoundError, "absent from the export"):
            contract.selected_checkpoints("trajectory", [], [1800], self.source)
        with self.assertRaisesRegex(FileNotFoundError, "pan_cancer_probe4/model_input.npy"):
            contract.collect_inputs(self.source, contract.PAPER_PROBES, self.root)
        wrong = self.root / contract.MATCHING / "model_input.npy"
        wrong.parent.mkdir(parents=True)
        wrong.write_bytes(b"not the frozen matrix")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            contract.collect_inputs(self.source, contract.PAPER_PROBES, self.root)

    def test_cpu_trajectory_and_comparison_checkpoint_adapters(self):
        for study, arm, step in (("trajectory", "M1000_128d", 0), ("trajectory", "M1000_128d", 558000),
                                 ("comparisons", "B", 0), ("comparisons", "R", 0), ("comparisons", "J", 0),
                                 ("comparisons", "M1000", 0)):
            with self.subTest(study=study, arm=arm, step=step):
                _, records, sources = contract.selected_checkpoints(study, [arm], [step], self.source)
                if study == "trajectory":
                    sources["canonical_config"] = contract.input_record(contract.CANONICAL / "config.json")
                plan = dict(study=study, sources=sources, historical_code=self.code(study, contract.PROBES))
                with historical_runtime(plan, self.root):
                    adapter = load_adapter(plan, records[0], torch.device("cpu"))
                    self.assertFalse(adapter.model.training)
                    self.assertFalse(any(p.requires_grad for p in adapter.model.parameters()))
                    self.assertEqual(len(adapter.fingerprint(full=True)), 64)
                    from fdx_axis_study.extended_probes.pan_cancer_probe3 import fit_recovery
                    from fdx_axis_study.extended_probes.retrieval import retrieval_statistics

                    self.assertTrue(callable(fit_recovery))
                    self.assertTrue(callable(retrieval_statistics))

    def fixture_data(self):
        names = {}
        x = np.broadcast_to(np.array([1., 2., 5., 7.], dtype=np.float32)[:, None], (4, 64)).copy()
        patients = [dict(patient=f"toy-{i}", cancer=cancer, pan_index=i, source_row=i, union_row=i)
                    for i, cancer in enumerate(["A", "A", "B", "B"])]
        views = [dict(draw=i, A=list(range(44)), B=list(range(44, 64))) for i in range(5)]
        arrays = {
            f"{contract.MATCHING}/model_input.npy": x,
            f"{contract.PATHWAYS}/pathways.npz": dict(membership=np.ones((2, 64), dtype=np.uint8),
                                                    collections=np.array(["Reactome", "KEGG"]), names=np.array(["a", "b"])),
            f"{contract.PATHWAYS}/bootstrap.npz": dict(pan=np.array([[1, 1, 1, 1], [2, 0, 0, 2]])),
        }
        records = {
            f"{contract.MATCHING}/patients.json": patients,
            f"{contract.MATCHING}/protocol.json": dict(cancers=["A", "B"], masks=views, patients=len(patients)),
            f"{contract.PATHWAYS}/pan_cancer_patients.json": patients,
        }
        for logical, content in {**arrays, **records, f"{contract.PATHWAYS}/gene_names.txt": [f"g{i}" for i in range(64)]}.items():
            path = self.root / "inputs" / logical
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".npy":
                np.save(path, content)
            elif path.suffix == ".npz":
                np.savez_compressed(path, **content)
            elif path.suffix == ".txt":
                path.write_text("\n".join(content), encoding="utf-8")
            else:
                path.write_bytes(contract.json_bytes(content))
            names[logical] = contract.input_record(path)
        return names

    def test_cpu_scoring_retry_and_collection_without_cms(self):
        output = self.root / "output"
        study = "trajectory"
        registry, checkpoints, sources = contract.selected_checkpoints(study, [], [0], self.source)
        probes = contract.PAPER_PROBES
        data = self.fixture_data()
        plan = dict(schema=contract.SCHEMA, study=study, probes=list(probes), registry=registry,
                    checkpoints=checkpoints, sources=sources, historical_code=self.code(study, probes),
                    data=data, local_code=[])
        run.install_plan(output, plan)
        self.assertEqual(run.inspect(output)["completed"], 0)
        with self.assertRaisesRegex(ValueError, "Pending checkpoint indices: 0"):
            run.inspect(output, collecting=True)
        from scoring.measure import score_probe

        def stop_after_pathways(probe, adapter, inputs, stage):
            if probe == "patient_matching":
                raise RuntimeError("test interruption")
            score_probe(probe, adapter, inputs, stage)

        with patch("scoring.run.check_runtime"), patch("scoring.runtime.load_adapter", return_value=TinyAdapter()), \
             patch("scoring.measure.GENES", 64), patch("scoring.measure.PAN_COUNTS", (2, 2)):
            with patch("scoring.measure.score_probe", side_effect=stop_after_pathways):
                with self.assertRaisesRegex(RuntimeError, "test interruption"):
                    run.score(output, 0, "cpu")
            self.assertEqual(run.inspect(output)["pending"], [dict(index=0, probes=["patient_matching"])])
            with patch("scoring.measure.score_probe", wraps=score_probe) as retry:
                self.assertFalse(run.score(output, 0, "cpu")["reused"])
                self.assertEqual([call.args[0] for call in retry.call_args_list], ["patient_matching"])
        self.assertTrue(run.score(output, 0, "cpu")["reused"])
        collected = run.inspect(output, collecting=True)
        self.assertEqual(collected["completed"], 2)
        self.assertEqual(run.inspect(output, collecting=True), collected)
        pathway = run.task_folder(output, 0, "pathway_neighbors")
        matching = run.task_folder(output, 0, "patient_matching")
        rows = {r["metric"]: r["value"] for r in json.loads((matching / "summary.json").read_text())}
        self.assertAlmostEqual(rows["self_energy"], 0., places=12)
        self.assertAlmostEqual(rows["same_cancer_energy"], 2.5, places=12)
        self.assertAlmostEqual(rows["other_cancer_energy"], 21.5, places=12)
        self.assertAlmostEqual(rows["full_order_rate"], 1., places=12)
        with np.load(pathway / "pathway.npz") as npz:
            np.testing.assert_array_equal(npz["hits"] / npz["counts"], np.full((4, 2), 20.))
        (matching / "energies.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Changed scoring artifact"):
            run.inspect(output, collecting=True)


if __name__ == "__main__":
    unittest.main()
