from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foundationdx_byod.data import (
    ExpressionScaler,
    prepare_targets,
    read_and_align_expression,
    read_outcomes,
    transform_input_scale,
)


def _mapping(tmp_path: Path) -> Path:
    path = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "ensembl_id": ["ENSG000001", "ENSG000002", "ENSG000003", "ENSG000003"],
            "gene_symbol": ["GENE1", "GENE1", "CONFLICT_A", "CONFLICT_B"],
        }
    ).to_csv(path, index=False)
    return path


def test_ensembl_versions_par_y_ambiguity_and_many_to_one_mean(tmp_path: Path) -> None:
    expression = tmp_path / "expression.tsv"
    pd.DataFrame(
        {
            "sample": ["s1", "s2"],
            "ENSG000001.12": [1.0, 5.0],
            "ENSG000002.3_PAR_Y": [3.0, 9.0],
            "ENSG000003.1": [100.0, 200.0],
            "ENSG999999.1": [7.0, 8.0],
        }
    ).to_csv(expression, sep="\t", index=False)
    aligned = read_and_align_expression(
        expression,
        "sample",
        "auto",
        ["GENE1", "GENE2", "GENE3"],
        _mapping(tmp_path),
        warn_overlap_fraction=0.3,
        min_overlap_fraction=0.3,
        min_overlap_genes=1,
        cohort="train",
    )
    np.testing.assert_allclose(aligned.values[:, 0], [2.0, 7.0])
    assert np.isnan(aligned.values[:, 1:]).all()
    assert aligned.present_mask.tolist() == [True, False, False]
    assert aligned.audit["n_ambiguous_mapping_ids"] == 1
    assert aligned.audit["n_duplicate_source_columns_collapsed"] == 1
    assert set(aligned.alignment["status"]) >= {"duplicated_present", "unmapped", "missing"}


def test_duplicate_collapse_precedes_tpm_transform(tmp_path: Path) -> None:
    expression = tmp_path / "expression.csv"
    pd.DataFrame({"sample_id": ["s1"], "ENSG000001": [0.0], "ENSG000002": [8.0]}).to_csv(
        expression, index=False
    )
    aligned = read_and_align_expression(
        expression,
        "sample_id",
        "ensembl",
        ["GENE1"],
        _mapping(tmp_path),
        warn_overlap_fraction=0.8,
        min_overlap_fraction=0.2,
        min_overlap_genes=1,
    )
    transformed = transform_input_scale(aligned.values, "tpm")
    np.testing.assert_allclose(transformed[0, 0], np.log(5.0), rtol=1e-6)


def test_mixed_identifiers_are_rejected(tmp_path: Path) -> None:
    expression = tmp_path / "mixed.csv"
    pd.DataFrame({"sample_id": ["s1"], "ENSG000001.1": [1], "TP53": [2]}).to_csv(expression, index=False)
    with pytest.raises(ValueError, match="Mixed Ensembl"):
        read_and_align_expression(expression, "sample_id", "auto", ["GENE1", "TP53"], _mapping(tmp_path), 0.5, 0.1, 1)


def test_low_overlap_threshold_and_override(tmp_path: Path) -> None:
    expression = tmp_path / "symbols.csv"
    pd.DataFrame({"sample_id": ["s1"], "A": [1.0]}).to_csv(expression, index=False)
    with pytest.raises(ValueError, match="minimums"):
        read_and_align_expression(
            expression,
            "sample_id",
            "symbol",
            ["A", "B", "C", "D", "E"],
            None,
            min_overlap_fraction=0.3,
            min_overlap_genes=2,
        )
    with pytest.warns(UserWarning):
        result = read_and_align_expression(
            expression,
            "sample_id",
            "symbol",
            ["A", "B", "C", "D", "E"],
            None,
            min_overlap_fraction=0.3,
            min_overlap_genes=2,
            allow_low_overlap=True,
        )
    assert result.audit["n_present_model_genes"] == 1


def test_input_scale_contract() -> None:
    values = np.asarray([[0.0, 3.0, np.nan]])
    np.testing.assert_allclose(transform_input_scale(values, "tpm")[0, :2], np.log([1.0, 4.0]))
    np.testing.assert_allclose(transform_input_scale(values, "log1p_tpm")[0, :2], [0.0, 3.0])
    np.testing.assert_allclose(transform_input_scale(values, "log2_tpm_plus_1")[0, :2], [0.0, 3 * np.log(2)])
    with pytest.warns(UserWarning):
        np.testing.assert_allclose(transform_input_scale(np.asarray([[-2.0]]), "log_expression"), [[-2.0]])
    with pytest.raises(ValueError, match="nonnegative"):
        transform_input_scale(np.asarray([[-1.0]]), "tpm")
    with pytest.raises(ValueError, match="Unsupported"):
        transform_input_scale(values, "raw_counts")


def test_scaler_neutralizes_absent_and_constant_genes_and_roundtrips(tmp_path: Path) -> None:
    training = np.asarray([[1.0, 5.0, np.nan], [3.0, 5.0, np.nan]])
    scaler = ExpressionScaler().fit(training, np.asarray([True, True, False]))
    assert scaler.training_present_mask_.tolist() == [True, True, False]
    assert scaler.constant_mask_.tolist() == [False, True, False]
    assert scaler.active_mask_.tolist() == [True, False, False]
    heldout = np.asarray([[4.0, 999.0, 1000.0]])
    np.testing.assert_allclose(scaler.transform(heldout, np.asarray([True, True, True])), [[2.0, 0.0, 0.0]])
    np.testing.assert_allclose(scaler.transform(heldout, np.asarray([False, True, True])), [[0.0, 0.0, 0.0]])
    path = tmp_path / "scaler.bin"
    scaler.save(path)
    loaded = ExpressionScaler.load(path)
    np.testing.assert_array_equal(loaded.active_mask_, scaler.active_mask_)
    np.testing.assert_allclose(loaded.transform(heldout, np.ones(3, dtype=bool)), [[2.0, 0.0, 0.0]])


def test_read_outcomes_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "outcomes.csv"
    pd.DataFrame({"id": ["x", "x"], "y": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate sample IDs"):
        read_outcomes(path, "id")


def test_prepare_binary_multiclass_regression_survival_and_groups() -> None:
    binary_frame = pd.DataFrame({"id": ["a", "b"], "label": ["no", "yes"], "site": [1, 2]})
    binary = prepare_targets(
        binary_frame,
        {"type": "binary", "columns": {"label": "label"}, "mappings": {"negative": "no", "positive": "yes"}},
        "id",
        "site",
    )
    assert binary.values.tolist() == [0, 1]
    assert binary.groups.tolist() == ["1", "2"]

    multiclass_frame = pd.DataFrame({"id": ["a", "b", "c"], "label": ["z", "a", "m"]})
    multiclass = prepare_targets(
        multiclass_frame, {"type": "multiclass", "columns": {"label": "label"}}, "id"
    )
    assert multiclass.metadata["class_order"] == ["a", "m", "z"]
    assert multiclass.values.tolist() == [2, 0, 1]
    external = prepare_targets(
        multiclass_frame.iloc[[0]],
        {"type": "multiclass", "columns": {"label": "label"}},
        "id",
        training=False,
        fitted_metadata=multiclass.metadata,
    )
    assert external.values.tolist() == [2]

    regression_frame = pd.DataFrame({"id": ["a", "b", "c"], "target": [1.0, 2.0, 5.0]})
    regression = prepare_targets(
        regression_frame, {"type": "regression", "columns": {"target": "target"}}, "id"
    )
    np.testing.assert_allclose(regression.raw_values, [1.0, 2.0, 5.0])
    assert regression.metadata["target_median"] == 2.0
    validation_regression = prepare_targets(
        pd.DataFrame({"id": ["d"], "target": [8.0]}),
        {"type": "regression", "columns": {"target": "target"}},
        "id",
        training=False,
        fitted_metadata=regression.metadata,
    )
    assert validation_regression.metadata["target_median"] == 2.0

    survival_frame = pd.DataFrame({"id": ["a", "b"], "event": [1, 0], "time": [2.0, 3.0]})
    survival = prepare_targets(
        survival_frame,
        {"type": "survival", "columns": {"event": "event", "time": "time"}},
        "id",
    )
    assert survival.event.tolist() == [1, 0]
    assert survival.time.tolist() == [2.0, 3.0]
    with pytest.raises(ValueError, match="strictly positive"):
        prepare_targets(
            pd.DataFrame({"id": ["a", "b"], "event": [1, 0], "time": [0.0, 1.0]}),
            {"type": "survival", "columns": {"event": "event", "time": "time"}},
            "id",
        )
