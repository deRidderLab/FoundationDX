"""Integrity, synthetic reference and deployment tests for the paper encoder."""
import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
import pytest
import torch

from foundationdx_byod import load_config, load_deployment, predict
from foundationdx_byod.deployment import save_deployment_bundle
from foundationdx_byod.heads import fit_head, predict_fit
from foundationdx_byod.models import MODEL_KEY, load_encoder, load_registry
from foundationdx_byod.preprocessing import NativeExpressionScaler

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def test_release_license_and_citation_match_package():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "LicenseRef-FoundationDX-EULA"
    assert project["license-files"] == ["LICENSE.md"]
    assert (ROOT / "LICENSE.md").read_bytes() == (ROOT.parent / "LICENSE.md").read_bytes()
    citation = (ROOT / "CITATION.md").read_text(encoding="utf-8")
    assert project["urls"]["Preprint"] in citation
    assert f"BYOD v{project['version']}" in citation
    assert f"foundationdx_byod-{project['version']}-py3-none-any.whl" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_reject_other_epochs_and_registries(tmp_path):
    registry = json.loads((ASSETS / "model_registry.json").read_bytes())
    assert set(registry["models"]) == {MODEL_KEY}
    registry["models"]["untrained_encoder"] = registry["models"][MODEL_KEY]
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="only"):
        load_registry(path)
    config = json.loads((ROOT / "config.json").read_bytes())
    config["model"]["name"] = "m1000_128d_step576000"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="model"):
        load_config(path)


def test_reference_and_deployment(tmp_path):
    torch.set_num_threads(1)
    entry = load_registry(ASSETS / "model_registry.json")["models"][MODEL_KEY]
    encoder = load_encoder(entry, "cpu")
    with np.load(entry["reference"], allow_pickle=False) as ref:
        scaler = NativeExpressionScaler.from_entry(entry)
        standardized = scaler.transform(ref["input_log1p"], np.ones(len(encoder.gene_order), dtype=bool))
        np.testing.assert_array_equal(standardized, ref["input_standardized"])
        tokens = np.concatenate([encoder.encode_tokens(row[None]) for row in standardized])
        np.testing.assert_allclose(tokens[:, ref["gene_indices"]], ref["tokens_selected"], atol=2e-5, rtol=1e-5)
        with torch.inference_mode():
            backbone = encoder.model.backbone
            slots = backbone.global_encoder.pma(torch.from_numpy(tokens))
            pooled = backbone.pooled_features(slots).numpy()
        np.testing.assert_allclose(pooled, ref["pooled"], atol=2e-5, rtol=1e-5)
        expression = pd.DataFrame(ref["input_log1p"], columns=encoder.gene_order)
    assert all(not parameter.requires_grad for parameter in encoder.model.parameters())
    fit = fit_head(tokens, task="binary", target=[0, 1], rank=2, learning_rate=0.001,
                   epochs=1, batch_size=2, seed=3, device="cpu")
    expected = predict_fit(fit, tokens, device="cpu")
    config = load_config(ROOT / "config.json")
    contract = {k: config["input"][k] for k in ("scale", "sample_id_column", "gene_id_type",
                "warn_overlap_fraction", "min_overlap_fraction", "min_overlap_genes", "allow_low_overlap")}
    contract.update(normalization=entry["preprocessing_kind"], checkpoint_pretraining_statistics_applied=True,
                    preprocessing_sha256=entry["preprocessing_sha256"], token_batch_size=1)
    destination = tmp_path / "deployment"
    save_deployment_bundle(destination, entry=entry, asset_root=ASSETS, gene_order=encoder.gene_order,
                           scaler=scaler, fit=fit, task_metadata={"task_type": "binary"},
                           input_contract=contract, standardized_reconstruction_input=standardized[:1],
                           reconstruction_prediction=expected[:1])
    restored = load_deployment(destination, device="cpu")
    expression.insert(0, "sample_id", ["synthetic_1", "synthetic_2"])
    csv = tmp_path / "expression.csv"
    expression.to_csv(csv, index=False)
    observed = predict(restored, csv)
    assert list(observed["sample_id"]) == ["synthetic_1", "synthetic_2"]
    np.testing.assert_allclose(observed["probability"], expected.ravel(), atol=2e-5, rtol=2e-4)


def test_installer_rejects_bad_archive_before_writing(tmp_path):
    import install_assets

    corrupted = tmp_path / "corrupted.zip"
    corrupted.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        install_assets.install(corrupted, tmp_path / "assets")
    assert not (tmp_path / "assets").exists()


def test_missing_or_damaged_checkpoint_is_named(tmp_path):
    from foundationdx_byod.models import validate_model_assets

    entry = load_registry(ASSETS / "model_registry.json")["models"][MODEL_KEY]
    path = tmp_path / "checkpoint.pt"
    entry["checkpoint"] = str(path)
    with pytest.raises(FileNotFoundError, match="install_assets.py"):
        validate_model_assets(entry)
    path.write_bytes(b"incorrect weights")
    with pytest.raises(ValueError, match="checkpoint SHA256 mismatch"):
        validate_model_assets(entry)
