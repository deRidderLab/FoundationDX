import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from foundationdx_byod import data, load_config
from foundationdx_byod.deployment import _discover_asset_root, predict_with_deployment
from foundationdx_byod.pipeline import _load_cohort
from foundationdx_byod.resources import ensembl_mapping_path, resource_root


def test_asset_defaults_independent_of_study_location(tmp_path, monkeypatch):
    root = resource_root()
    template = json.loads((root / "config.json").read_text())
    template["model"].pop("asset_root", None)
    template["model"].pop("registry_path", None)
    config_path = tmp_path / "study.json"
    config_path.write_text(json.dumps(template))
    mapping = tmp_path / "annotation.csv"
    monkeypatch.setenv("FOUNDATIONDX_ENSEMBL_MAPPING", str(mapping))
    config = load_config(config_path)
    assets = root / "assets"
    assert Path(config["model"]["asset_root"]) == assets == _discover_asset_root(tmp_path, None)
    assert Path(config["_mapping_path"]) == mapping
    assert Path(config["output"]["directory"]) == tmp_path / "outputs"
    monkeypatch.delenv("FOUNDATIONDX_ENSEMBL_MAPPING")
    assert ensembl_mapping_path(assets) == assets / "mappings/ensembl_to_symbol.csv"


def test_pinned_mapping_used_for_training_and_prediction(tmp_path, monkeypatch):
    mapping = tmp_path / "annotation.csv"
    mapping.write_bytes(b"ensembl_id,gene_symbol\nENSG123,TP53\n")
    expected = hashlib.sha256(mapping.read_bytes()).hexdigest()
    provenance = tmp_path / "assets/mappings/ensembl_to_symbol.provenance.json"
    provenance.parent.mkdir(parents=True)
    provenance.write_text(json.dumps({"compact_mapping_sha256": expected}))
    monkeypatch.setattr(data, "resource_root", lambda: tmp_path)
    monkeypatch.setenv("FOUNDATIONDX_ENSEMBL_MAPPING", str(mapping))

    expression = tmp_path / "expression.csv"
    expression.write_text("sample_id,ENSG123\nsynthetic,3.0\n")
    contract = {
        "gene_id_type": "auto",
        "scale": "log1p_tpm",
        "sample_id_column": "sample_id",
        "warn_overlap_fraction": 0.8,
        "min_overlap_fraction": 0.2,
        "min_overlap_genes": 1,
        "allow_low_overlap": False,
    }

    def load_cohort():
        return _load_cohort(
            "training", {**contract, "expression": expression}, {}, ["TP53"],
            ensembl_mapping_path(tmp_path / "assets"), None,
            labeled=False, training_targets=False, entry={},
        )

    aligned = load_cohort()
    assert aligned.audit["mapping_sha256"] == expected
    assert aligned.expression.tolist() == [[3.0]]
    mapping.write_bytes(mapping.read_bytes().replace(b"TP53", b"TP63"))
    with pytest.raises(ValueError, match="mapping SHA-256"):
        load_cohort()
    deployment = SimpleNamespace(
        metadata={"input_contract": contract}, gene_order=["TP53"],
        encoder=SimpleNamespace(entry={"_asset_root": str(tmp_path / "assets")}),
    )
    with pytest.raises(ValueError, match="mapping SHA-256"):
        predict_with_deployment(deployment, expression)

    expression.write_text("sample_id,TP53\nsynthetic,7.0\n")
    assert load_cohort().expression.tolist() == [[7.0]]
