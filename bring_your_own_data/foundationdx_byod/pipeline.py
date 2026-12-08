"""End-to-end BYOD preflight, cross-validation, refit, and scoring workflow."""

from __future__ import annotations

import gc
import json
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config, public_config
from .data import (
    AlignedExpression,
    PreparedTargets,
    prepare_targets,
    read_and_align_expression,
    read_outcomes,
)
from .deployment import model_identity, probability_label, save_deployment_bundle, save_head_artifacts
from .heads import (
    HeadFitResult,
    binary_metrics,
    candidate_for_stage,
    expand_candidates,
    fit_head,
    harrell_c_index,
    multiclass_metrics,
    predict_fit,
    regression_metrics,
    select_best_candidate,
)
from .models import FrozenEncoder, encoder_identity, load_encoder, load_registry, model_reporting, read_gene_order, validate_model_assets
from .preprocessing import (
    NATIVE_KIND, ExpressionPreprocessor, make_expression_scaler,
    preprocessing_kind, split_preprocessing_audit, transform_model_input,
)
from .splits import make_inner_folds, make_outer_folds
from .tokens import TokenArray, extract_tokens, token_disk_bytes
from .utils import resolve_device, seed_everything, sequence_sha256, software_versions, stable_sha256, write_json


@dataclass
class Cohort:
    name: str
    sample_ids: list[str]
    expression: np.ndarray
    present_mask: np.ndarray
    targets: PreparedTargets | None
    alignment: pd.DataFrame
    audit: dict[str, Any]


def _ensure_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    return load_config(config) if isinstance(config, (str, Path)) else config


def run_directory(config: dict[str, Any]) -> Path:
    return Path(config["output"]["directory"]) / config["run_name"]


def _config_sha256(config: dict[str, Any]) -> str:
    return stable_sha256(public_config(config))


def _prepare_output(config: dict[str, Any]) -> Path:
    root = run_directory(config)
    if root.exists() and any(root.iterdir()):
        same_preflight = False
        existing_config = root / "config.resolved.json"
        if existing_config.is_file() and not (root / "run_summary.json").exists():
            try:
                same_preflight = json.loads(existing_config.read_text(encoding="utf-8")) == public_config(config)
            except (OSError, json.JSONDecodeError):
                same_preflight = False
        if not same_preflight:
            if not bool(config["output"]["overwrite"]):
                raise FileExistsError(
                    f"Output already exists: {root}. Choose a new run_name or set output.overwrite=true."
                )
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = root.with_name(f"{root.name}.previous-{stamp}")
            sequence = 1
            while backup.exists():
                backup = root.with_name(f"{root.name}.previous-{stamp}-{sequence}")
                sequence += 1
            root.rename(backup)
    for relative in ["artifacts", "logs", "deployment"]:
        (root / relative).mkdir(parents=True, exist_ok=True)
    write_json(root / "config.resolved.json", public_config(config))
    return root


def _input_kwargs(section: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id_column": section["sample_id_column"],
        "gene_id_type": section["gene_id_type"],
        "warn_overlap_fraction": float(section["warn_overlap_fraction"]),
        "min_overlap_fraction": float(section["min_overlap_fraction"]),
        "min_overlap_genes": int(section["min_overlap_genes"]),
        "allow_low_overlap": bool(section["allow_low_overlap"]),
    }


def _align_outcomes(
    aligned: AlignedExpression,
    section: dict[str, Any],
    task: dict[str, Any],
    group_column: str | None,
    *,
    training: bool,
    fitted_metadata: dict[str, Any] | None = None,
) -> tuple[list[int], PreparedTargets]:
    if not section.get("outcomes"):
        raise ValueError("This evaluation mode requires an outcomes table")
    outcomes = read_outcomes(section["outcomes"], section["sample_id_column"])
    indexed = outcomes.set_index(section["sample_id_column"], drop=False)
    sample_ids = [sample_id for sample_id in aligned.sample_ids if sample_id in indexed.index]
    if not sample_ids:
        raise ValueError("Expression and outcomes have no overlapping sample IDs")
    subset = indexed.loc[sample_ids].reset_index(drop=True)
    targets = prepare_targets(
        subset,
        task,
        sample_id_column=section["sample_id_column"],
        group_column=group_column,
        training=training,
        fitted_metadata=fitted_metadata,
    )
    positions = {sample_id: index for index, sample_id in enumerate(aligned.sample_ids)}
    return [positions[sample_id] for sample_id in sample_ids], targets


def _load_cohort(
    name: str,
    section: dict[str, Any],
    task: dict[str, Any],
    gene_order: list[str],
    mapping_path: str | Path,
    group_column: str | None,
    *,
    labeled: bool,
    training_targets: bool,
    entry: dict[str, Any],
    fitted_metadata: dict[str, Any] | None = None,
) -> Cohort:
    aligned = read_and_align_expression(
        section["expression"],
        gene_order=gene_order,
        mapping_path=mapping_path,
        verify_paper_mapping=True,
        cohort=name,
        **_input_kwargs(section),
    )
    transformed = transform_model_input(aligned.values, section["scale"], entry)
    aligned.audit.update({
        "input_scale": section["scale"],
        "normalization": preprocessing_kind(entry),
        "checkpoint_pretraining_statistics_applied": preprocessing_kind(entry) == NATIVE_KIND,
    })
    if not labeled:
        return Cohort(name, aligned.sample_ids, transformed, aligned.present_mask, None, aligned.alignment, aligned.audit)
    positions, targets = _align_outcomes(
        aligned,
        section,
        task,
        group_column,
        training=training_targets,
        fitted_metadata=fitted_metadata,
    )
    audit = {
        **aligned.audit,
        "n_labeled_expression_overlap": len(positions),
        "n_expression_rows_without_outcomes": len(aligned.sample_ids) - len(positions),
    }
    return Cohort(
        name,
        targets.sample_ids,
        transformed[np.asarray(positions, dtype=int)],
        aligned.present_mask,
        targets,
        aligned.alignment,
        audit,
    )


def _split_kwargs(cohort: Cohort, indices: np.ndarray | None = None) -> dict[str, Any]:
    assert cohort.targets is not None
    target = cohort.targets
    take = np.arange(len(cohort.sample_ids)) if indices is None else np.asarray(indices, dtype=int)
    task = target.metadata["task_type"]
    kwargs: dict[str, Any] = {"task": task, "n_samples": len(take)}
    if task in {"binary", "multiclass"}:
        kwargs["target"] = target.values[take]
    elif task == "regression":
        kwargs["target"] = target.raw_values[take]
    else:
        kwargs["event"] = target.event[take]
    if target.groups is not None:
        kwargs["groups"] = target.groups[take]
    return kwargs


def _fit_args(cohort: Cohort, indices: np.ndarray) -> dict[str, Any]:
    assert cohort.targets is not None
    task = cohort.targets.metadata["task_type"]
    indices = np.asarray(indices, dtype=int)
    if task == "survival":
        return {"time": cohort.targets.time[indices], "event": cohort.targets.event[indices]}
    if task == "regression":
        return {"target": cohort.targets.raw_values[indices]}
    return {"target": cohort.targets.values[indices]}


def _metric(task: str, cohort: Cohort, indices: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    assert cohort.targets is not None
    indices = np.asarray(indices, dtype=int)
    if task == "binary":
        return binary_metrics(cohort.targets.values[indices], prediction.reshape(-1))
    if task == "multiclass":
        return multiclass_metrics(cohort.targets.values[indices], prediction)
    if task == "regression":
        return regression_metrics(cohort.targets.raw_values[indices], prediction.reshape(-1))
    return {"c_index": harrell_c_index(cohort.targets.time[indices], cohort.targets.event[indices], prediction.reshape(-1))}


def _selection_value(task: str, metrics: dict[str, float]) -> float:
    return {
        "binary": metrics.get("auroc", float("nan")),
        "multiclass": metrics.get("macro_f1", float("nan")),
        "regression": metrics.get("rmse", float("nan")),
        "survival": metrics.get("c_index", float("nan")),
    }[task]


def _n_classes(cohort: Cohort) -> int | None:
    assert cohort.targets is not None
    return len(cohort.targets.metadata["class_order"]) if cohort.targets.metadata["task_type"] == "multiclass" else None


def _extract(
    encoder: FrozenEncoder,
    values: np.ndarray,
    sample_ids: list[str],
    config: dict[str, Any],
    root: Path,
    cache_name: str,
) -> TokenArray:
    mode = config["tokens"]["mode"]
    cache_root = root / "artifacts" / ("token_cache" if mode == "keep" else ".temporary_tokens")
    return extract_tokens(
        encoder,
        values,
        sample_ids,
        cache_root,
        model_name=encoder.entry["name"],
        model_sha256=encoder.entry["checkpoint_sha256"],
        encoder_identity=encoder_identity(encoder.entry),
        mode=mode,
        dtype=config["tokens"]["dtype"],
        batch_size=int(config["tokens"]["batch_size"]),
        cache_name=cache_name,
    )


def _release(array: TokenArray, config: dict[str, Any]) -> None:
    if config["tokens"]["mode"] != "temporary" or array.path is None:
        return
    path = array.path
    del array.values
    gc.collect()
    path.unlink(missing_ok=True)
    path.with_suffix(".identity.json").unlink(missing_ok=True)


def _fit_one(
    tokens: np.ndarray,
    cohort: Cohort,
    indices: np.ndarray,
    candidate: dict[str, Any],
    stage: str,
    config: dict[str, Any],
    seed: int,
) -> HeadFitResult:
    task = cohort.targets.metadata["task_type"] if cohort.targets is not None else config["task"]["type"]
    params = candidate_for_stage(candidate, stage)
    return fit_head(
        tokens,
        task=task,
        **_fit_args(cohort, indices),
        **params,
        batch_size=None if task == "survival" else int(config["optimization"]["batch_size"]),
        n_classes=_n_classes(cohort),
        seed=seed,
        device=config["optimization"]["device"],
    )


def _tune(
    cohort: Cohort,
    train_indices: np.ndarray,
    encoder: FrozenEncoder,
    config: dict[str, Any],
    root: Path,
    artifact_scope: Path,
    scope_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assert cohort.targets is not None
    task = cohort.targets.metadata["task_type"]
    candidates = expand_candidates(
        config["optimization"]["preset"],
        task,
        custom_candidates=config["optimization"].get("custom_candidates"),
    )
    train_indices = np.asarray(train_indices, dtype=int)
    folds = make_inner_folds(
        n_splits=int(config["evaluation"]["inner_folds"]),
        seed=int(config["seed"]),
        **_split_kwargs(cohort, train_indices),
    )
    scores: list[list[float]] = [[] for _ in candidates]
    records: list[dict[str, Any]] = []
    for inner_fold, (relative_train, relative_validation) in enumerate(folds, start=1):
        subtrain = train_indices[relative_train]
        validation = train_indices[relative_validation]
        scaler = make_expression_scaler(encoder.entry, cohort.expression[subtrain], cohort.present_mask)
        inner_dir = artifact_scope / f"inner_{inner_fold}"
        scaler.save(inner_dir / "expression_scaler.npz")
        write_json(
            inner_dir / "preprocessing_audit.json",
            {
                **split_preprocessing_audit(scaler, [cohort.sample_ids[index] for index in subtrain]),
                "validation_sample_ids": [cohort.sample_ids[index] for index in validation],
            },
        )
        train_standardized = scaler.transform(cohort.expression[subtrain], cohort.present_mask)
        validation_standardized = scaler.transform(cohort.expression[validation], cohort.present_mask)
        train_cache = _extract(
            encoder,
            train_standardized,
            [cohort.sample_ids[index] for index in subtrain],
            config,
            root,
            f"{scope_name}_inner_{inner_fold}_train",
        )
        validation_cache = _extract(
            encoder,
            validation_standardized,
            [cohort.sample_ids[index] for index in validation],
            config,
            root,
            f"{scope_name}_inner_{inner_fold}_validation",
        )
        for candidate_index, candidate in enumerate(candidates):
            fit = _fit_one(
                train_cache.values,
                cohort,
                subtrain,
                candidate,
                "inner",
                config,
                int(config["seed"]) + inner_fold * 1000 + candidate_index,
            )
            prediction = predict_fit(
                fit,
                validation_cache.values,
                device=config["optimization"]["device"],
            )
            metrics = _metric(task, cohort, validation, prediction)
            score = _selection_value(task, metrics)
            scores[candidate_index].append(score)
            records.append(
                {
                    "scope": scope_name,
                    "inner_fold": inner_fold,
                    "candidate_index": candidate_index,
                    **candidate,
                    "selection_metric": "rmse" if task == "regression" else {"binary": "auroc", "multiclass": "macro_f1", "survival": "c_index"}[task],
                    "selection_score": score,
                    **metrics,
                }
            )
        _release(train_cache, config)
        _release(validation_cache, config)
    means = [float(np.nanmean(values)) if values else float("nan") for values in scores]
    for candidate_index, (candidate, mean) in enumerate(zip(candidates, means)):
        records.append(
            {
                "scope": scope_name,
                "inner_fold": "mean",
                "candidate_index": candidate_index,
                **candidate,
                "selection_score": mean,
            }
        )
    return select_best_candidate(candidates, means, task=task), records


def _save_fold_artifacts(
    directory: Path,
    scaler: ExpressionPreprocessor,
    fit: HeadFitResult,
    train_ids: list[str],
    test_ids: list[str],
) -> dict[str, Any]:
    scaler.save(directory / "expression_scaler.npz")
    save_head_artifacts(directory, fit)
    audit = {
        **split_preprocessing_audit(scaler, train_ids),
        "held_out_sample_ids": test_ids,
        "head_training_sample_ids_sha256": sequence_sha256(train_ids),
        "held_out_sample_ids_sha256": sequence_sha256(test_ids),
    }
    audit["fit_sample_ids_sha256"] = sequence_sha256(audit["fit_sample_ids"])
    write_json(directory / "preprocessing_audit.json", audit)
    return audit


def _prediction_frame(
    cohort: Cohort,
    indices: np.ndarray,
    prediction: np.ndarray,
    *,
    split: str,
    fold: int | str,
) -> pd.DataFrame:
    assert cohort.targets is not None
    indices = np.asarray(indices, dtype=int)
    frame = pd.DataFrame(
        {
            "sample_id": [cohort.sample_ids[index] for index in indices],
            "cohort": cohort.name,
            "split": split,
            "fold": fold,
        }
    )
    task = cohort.targets.metadata["task_type"]
    if task == "binary":
        frame["observed"] = cohort.targets.values[indices]
        frame["probability"] = prediction.reshape(-1)
        frame["prediction"] = (frame["probability"] >= 0.5).astype(int)
    elif task == "multiclass":
        frame["observed"] = cohort.targets.raw_values[indices]
        classes = cohort.targets.metadata["class_order"]
        for class_index, label in enumerate(classes):
            frame[f"probability_{class_index}_{probability_label(label, class_index)}"] = prediction[:, class_index]
        selected = np.argmax(prediction, axis=1)
        frame["prediction"] = [classes[int(index)] for index in selected]
    elif task == "regression":
        frame["observed"] = cohort.targets.raw_values[indices]
        frame["prediction"] = prediction.reshape(-1)
    else:
        frame["event"] = cohort.targets.event[indices]
        frame["time"] = cohort.targets.time[indices]
        frame["risk"] = prediction.reshape(-1)
    return frame


def _fit_full(
    train: Cohort,
    encoder: FrozenEncoder,
    config: dict[str, Any],
    root: Path,
) -> tuple[ExpressionPreprocessor, HeadFitResult, TokenArray, list[dict[str, Any]], dict[str, Any]]:
    all_indices = np.arange(len(train.sample_ids), dtype=int)
    best, tuning = _tune(
        train,
        all_indices,
        encoder,
        config,
        root,
        root / "artifacts" / "deployment_tuning",
        "deployment",
    )
    scaler = make_expression_scaler(encoder.entry, train.expression, train.present_mask)
    standardized = scaler.transform(train.expression, train.present_mask)
    cache = _extract(encoder, standardized, train.sample_ids, config, root, "deployment_train")
    fit = _fit_one(cache.values, train, all_indices, best, "final", config, int(config["seed"]) + 900000)
    audit = _save_fold_artifacts(root / "artifacts" / "deployment_refit", scaler, fit, train.sample_ids, [])
    reconstruction_tokens = encoder.encode_tokens(standardized[:1])
    reconstruction_prediction = predict_fit(
        fit,
        reconstruction_tokens,
        device=config["optimization"]["device"],
    )
    input_contract = {
        "scale": config["input"]["scale"],
        "sample_id_column": config["input"]["sample_id_column"],
        "gene_id_type": config["input"]["gene_id_type"],
        "warn_overlap_fraction": config["input"]["warn_overlap_fraction"],
        "min_overlap_fraction": config["input"]["min_overlap_fraction"],
        "min_overlap_genes": config["input"]["min_overlap_genes"],
        "allow_low_overlap": config["input"]["allow_low_overlap"],
        "token_batch_size": config["tokens"]["batch_size"],
        "normalization": preprocessing_kind(encoder.entry),
        "missing_gene_value_after_standardization": 0.0,
        "checkpoint_pretraining_statistics_applied": preprocessing_kind(encoder.entry) == NATIVE_KIND,
    }
    if preprocessing_kind(encoder.entry) == NATIVE_KIND:
        input_contract["preprocessing_sha256"] = encoder.entry["preprocessing_sha256"]
    save_deployment_bundle(
        root / "deployment",
        entry=encoder.entry,
        asset_root=config["model"]["asset_root"],
        gene_order=encoder.gene_order,
        scaler=scaler,
        fit=fit,
        task_metadata=train.targets.metadata,
        input_contract=input_contract,
        standardized_reconstruction_input=standardized[:1],
        reconstruction_prediction=reconstruction_prediction,
    )
    return scaler, fit, cache, tuning, audit


def _preflight_folds(train: Cohort, config: dict[str, Any]) -> None:
    indices = np.arange(len(train.sample_ids), dtype=int)
    mode = config["evaluation"]["mode"]
    if mode == "nested_cv":
        outer = make_outer_folds(
            n_splits=int(config["evaluation"]["outer_folds"]),
            seed=int(config["seed"]),
            **_split_kwargs(train),
        )
        for train_index, _ in outer:
            make_inner_folds(
                n_splits=int(config["evaluation"]["inner_folds"]),
                seed=int(config["seed"]),
                **_split_kwargs(train, train_index),
            )
    else:
        make_inner_folds(
            n_splits=int(config["evaluation"]["inner_folds"]),
            seed=int(config["seed"]),
            **_split_kwargs(train, indices),
        )


def preflight(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    config = _ensure_config(config)
    root = _prepare_output(config)
    registry = load_registry(config["model"]["registry_path"], config["model"]["asset_root"])
    name = config["model"]["name"]
    if name not in registry["models"]:
        raise KeyError(f"Unknown model {name!r}")
    entry = registry["models"][name]
    asset_records = validate_model_assets(entry, verify_hashes=True)
    gene_order = read_gene_order(entry["gene_order"])
    mode = config["evaluation"]["mode"]
    alignments: list[pd.DataFrame] = []
    audits: dict[str, Any] = {}
    cohorts: dict[str, Cohort] = {}
    if mode == "predict_only":
        from .deployment import load_deployment

        deployment = load_deployment(
            config["deployment"]["bundle"],
            asset_root=config["model"]["asset_root"],
            device="cpu",
            verify_reconstruction=False,
        )
        if deployment.metadata["model_name"] != name:
            raise ValueError("predict_only config model does not match the deployment bundle")
        if deployment.task != config["task"]["type"]:
            raise ValueError("predict_only config task does not match the deployment bundle")
        contract = deployment.metadata["input_contract"]
        if config["input"]["scale"] != contract["scale"]:
            raise ValueError("predict_only input scale does not match the deployment bundle")
        prediction_section = {
            **config["input"],
            "warn_overlap_fraction": contract["warn_overlap_fraction"],
            "min_overlap_fraction": contract["min_overlap_fraction"],
            "min_overlap_genes": contract["min_overlap_genes"],
            "allow_low_overlap": contract["allow_low_overlap"],
        }
        train = _load_cohort(
            "prediction",
            prediction_section,
            config["task"],
            deployment.gene_order,
            config["_mapping_path"],
            None,
            labeled=False,
            training_targets=False,
            entry=entry,
        )
        cohorts["prediction"] = train
        alignments.append(train.alignment)
        audits["prediction"] = train.audit
    else:
        train = _load_cohort(
            "training",
            config["input"],
            config["task"],
            gene_order,
            config["_mapping_path"],
            config["evaluation"].get("group_column"),
            labeled=True,
            training_targets=True,
            entry=entry,
        )
        cohorts["training"] = train
        alignments.append(train.alignment)
        audits["training"] = train.audit
        _preflight_folds(train, config)
        if mode == "external_validation":
            external = _load_cohort(
                "external_validation",
                config["external"],
                config["task"],
                gene_order,
                config["_mapping_path"],
                None,
                labeled=True,
                training_targets=False,
                entry=entry,
                fitted_metadata=train.targets.metadata,
            )
            overlap = set(train.sample_ids).intersection(external.sample_ids)
            if overlap:
                raise ValueError(f"Training/external sample IDs overlap: {sorted(overlap)[:10]}")
            cohorts["external_validation"] = external
            alignments.append(external.alignment)
            audits["external_validation"] = external.audit
    pd.concat(alignments, ignore_index=True).to_csv(root / "gene_alignment.csv", index=False)
    bytes_per_sample = token_disk_bytes(1, len(gene_order), int(entry["token_dimension"]), config["tokens"]["dtype"])
    max_samples = max(len(cohort.sample_ids) for cohort in cohorts.values())
    report = {
        "status": "ok",
        "config_sha256": _config_sha256(config),
        "mode": mode,
        "run_directory": str(root),
        "model": name,
        **model_reporting(entry),
        "model_assets": asset_records,
        "cohorts": {key: value.audit for key, value in cohorts.items()},
        "token_cache": {
            "mode": config["tokens"]["mode"],
            "dtype": config["tokens"]["dtype"],
            "bytes_per_sample": bytes_per_sample,
            "estimated_largest_single_cache_bytes": bytes_per_sample * max_samples,
            "note": "Inner split caches are identity-checked and released after each split in temporary mode.",
        },
        "warnings": [
            "GPU execution is recommended for full-gene token extraction.",
            "log_expression input is an explicit cross-platform transfer contract and is not batch correction.",
        ] if any(section["scale"] == "log_expression" for section in [config["input"], *( [config["external"]] if config.get("external") else [])]) else ["GPU execution is recommended for full-gene token extraction."],
    }
    write_json(root / "preflight.json", report)
    write_json(root / "preprocessing_audit.json", audits)
    write_json(root / "model_identity.json", model_identity(entry, config["model"]["asset_root"]))
    write_json(root / "logs" / "software_versions.json", software_versions())
    return report


def _validate_preflight_report(config: dict[str, Any], report: dict[str, Any]) -> None:
    """Require a supplied preflight result to be the on-disk result for this config."""

    root = run_directory(config)
    if not isinstance(report, dict):
        raise ValueError("preflight_report must be the mapping returned by preflight()")
    if report.get("status") != "ok" or report.get("config_sha256") != _config_sha256(config):
        raise ValueError("preflight_report is not bound to the resolved configuration")
    if Path(str(report.get("run_directory", ""))).resolve() != root.resolve():
        raise ValueError("preflight_report points to a different run directory")
    required = [
        "config.resolved.json",
        "preflight.json",
        "gene_alignment.csv",
        "preprocessing_audit.json",
        "model_identity.json",
        "logs/software_versions.json",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Supplied preflight has incomplete on-disk artifacts: {missing}")
    try:
        disk_config = json.loads((root / "config.resolved.json").read_text(encoding="utf-8"))
        disk_report = json.loads((root / "preflight.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Supplied preflight artifacts are unreadable") from error
    if disk_config != public_config(config) or disk_report != report:
        raise ValueError("Supplied preflight does not match its resolved on-disk artifacts")


def _run_nested(
    train: Cohort,
    encoder: FrozenEncoder,
    config: dict[str, Any],
    root: Path,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    assert train.targets is not None
    task = train.targets.metadata["task_type"]
    outer = make_outer_folds(
        n_splits=int(config["evaluation"]["outer_folds"]),
        seed=int(config["seed"]),
        **_split_kwargs(train),
    )
    predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, Any]] = []
    tuning: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    scaler_audits: list[dict[str, Any]] = []
    for fold, (train_index, test_index) in enumerate(outer, start=1):
        fold_dir = root / "artifacts" / f"fold_{fold}"
        best, records = _tune(train, train_index, encoder, config, root, fold_dir, f"outer_{fold}")
        tuning.extend(records)
        scaler = make_expression_scaler(encoder.entry, train.expression[train_index], train.present_mask)
        train_standardized = scaler.transform(train.expression[train_index], train.present_mask)
        test_standardized = scaler.transform(train.expression[test_index], train.present_mask)
        train_cache = _extract(encoder, train_standardized, [train.sample_ids[i] for i in train_index], config, root, f"outer_{fold}_train")
        test_cache = _extract(encoder, test_standardized, [train.sample_ids[i] for i in test_index], config, root, f"outer_{fold}_test")
        fit = _fit_one(train_cache.values, train, train_index, best, "final", config, int(config["seed"]) + fold * 100000)
        predicted = predict_fit(fit, test_cache.values, device=config["optimization"]["device"])
        fold_metrics = _metric(task, train, test_index, predicted)
        metrics.append({"scope": "outer_fold", "fold": fold, "n": len(test_index), **fold_metrics})
        predictions.append(_prediction_frame(train, test_index, predicted, split="outer_test", fold=fold))
        audit = _save_fold_artifacts(
            fold_dir,
            scaler,
            fit,
            [train.sample_ids[i] for i in train_index],
            [train.sample_ids[i] for i in test_index],
        )
        scaler_audits.append({"scope": f"outer_{fold}", **audit})
        for index in test_index:
            fold_rows.append(
                {
                    "sample_id": train.sample_ids[index],
                    "fold": fold,
                    "role": "outer_test",
                    "group": None if train.targets.groups is None else train.targets.groups[index],
                }
            )
        _release(train_cache, config)
        _release(test_cache, config)
    combined = pd.concat(predictions, ignore_index=True)
    full_index = np.arange(len(train.sample_ids), dtype=int)
    if task == "binary":
        aggregate = binary_metrics(combined["observed"], combined["probability"])
    elif task == "multiclass":
        probability_columns = [column for column in combined if column.startswith("probability_")]
        aggregate = multiclass_metrics(train.targets.values[[train.sample_ids.index(value) for value in combined["sample_id"]]], combined[probability_columns].to_numpy())
    elif task == "regression":
        aggregate = regression_metrics(combined["observed"], combined["prediction"])
    else:
        aggregate = {"c_index": harrell_c_index(combined["time"], combined["event"], combined["risk"])}
    metrics.append({"scope": "out_of_fold", "fold": "all", "n": len(full_index), **aggregate})
    return predictions, metrics, tuning, fold_rows, scaler_audits


def run(config: dict[str, Any] | str | Path, preflight_report: dict[str, Any] | None = None) -> dict[str, Any]:
    config = _ensure_config(config)
    root = run_directory(config)
    if preflight_report is None:
        preflight_report = preflight(config)
    else:
        _validate_preflight_report(config, preflight_report)
    mode = config["evaluation"]["mode"]
    if mode == "predict_only":
        from .deployment import load_deployment, predict_with_deployment

        deployment = load_deployment(
            config["deployment"]["bundle"],
            asset_root=config["model"]["asset_root"],
            device=config["optimization"]["device"],
        )
        if deployment.metadata["model_name"] != config["model"]["name"]:
            raise ValueError("predict_only config model does not match the deployment bundle")
        if deployment.task != config["task"]["type"]:
            raise ValueError("predict_only config task does not match the deployment bundle")
        if deployment.metadata["input_contract"]["scale"] != config["input"]["scale"]:
            raise ValueError("predict_only input scale does not match the deployment bundle")
        predictions = predict_with_deployment(
            deployment,
            config["input"]["expression"],
            sample_id_column=config["input"]["sample_id_column"],
            gene_id_type=config["input"]["gene_id_type"],
            scale=config["input"]["scale"],
            output_path=root / "predictions.csv",
        )
        pd.DataFrame(columns=["scope", "fold"]).to_csv(root / "metrics.csv", index=False)
        pd.DataFrame(columns=["scope", "candidate_index"]).to_csv(root / "tuning_results.csv", index=False)
        pd.DataFrame({"sample_id": predictions["sample_id"], "role": "prediction"}).to_csv(root / "folds.csv", index=False)
        summary = {
            "status": "complete", "mode": mode, "run_directory": str(root),
            "n_predictions": len(predictions), "model": deployment.encoder.entry["name"],
            **model_reporting(deployment.encoder.entry),
        }
        write_json(root / "run_summary.json", summary)
        return summary

    seed_everything(int(config["seed"]), deterministic=True)
    device = resolve_device(config["optimization"]["device"])
    config["optimization"]["device"] = device
    registry = load_registry(config["model"]["registry_path"], config["model"]["asset_root"])
    entry = registry["models"][config["model"]["name"]]
    encoder = load_encoder(entry, device=device, verify_hashes=True)
    gene_order = encoder.gene_order
    train = _load_cohort(
        "training",
        config["input"],
        config["task"],
        gene_order,
        config["_mapping_path"],
        config["evaluation"].get("group_column"),
        labeled=True,
        training_targets=True,
        entry=entry,
    )
    predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    scaler_audits: list[dict[str, Any]] = []

    if mode == "nested_cv":
        predictions, metric_rows, tuning_rows, fold_rows, scaler_audits = _run_nested(train, encoder, config, root)
        scaler, fit, full_cache, deployment_tuning, deployment_audit = _fit_full(train, encoder, config, root)
        tuning_rows.extend(deployment_tuning)
        scaler_audits.append({"scope": "deployment", **deployment_audit})
        _release(full_cache, config)
    else:
        external = _load_cohort(
            "external_validation",
            config["external"],
            config["task"],
            gene_order,
            config["_mapping_path"],
            None,
            labeled=True,
            training_targets=False,
            entry=entry,
            fitted_metadata=train.targets.metadata,
        )
        if set(train.sample_ids).intersection(external.sample_ids):
            raise ValueError("Training and external validation sample IDs overlap")
        scaler, fit, full_cache, tuning_rows, deployment_audit = _fit_full(train, encoder, config, root)
        scaler_audits.append({"scope": "deployment", **deployment_audit})
        external_standardized = scaler.transform(external.expression, external.present_mask)
        external_cache = _extract(encoder, external_standardized, external.sample_ids, config, root, "external_validation")
        predicted = predict_fit(fit, external_cache.values, device=device)
        predictions.append(_prediction_frame(external, np.arange(len(external.sample_ids)), predicted, split="external_validation", fold="external"))
        metrics = _metric(config["task"]["type"], external, np.arange(len(external.sample_ids)), predicted)
        metric_rows.append({"scope": "external_validation", "fold": "external", "n": len(external.sample_ids), **metrics})
        fold_rows.extend({"sample_id": value, "fold": "external", "role": "external_validation", "group": None} for value in external.sample_ids)
        _release(full_cache, config)
        _release(external_cache, config)
        pd.concat([train.alignment, external.alignment], ignore_index=True).to_csv(root / "gene_alignment.csv", index=False)

    prediction_frame = pd.concat(predictions, ignore_index=True)
    prediction_frame.to_csv(root / "predictions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(root / "metrics.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(root / "tuning_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(root / "folds.csv", index=False)
    preprocessing = {
        "contract": (NATIVE_KIND if preprocessing_kind(entry) == NATIVE_KIND
                     else "training_split_only_expression_standardization"),
        "checkpoint_mean_std_runtime_dependency": preprocessing_kind(entry) == NATIVE_KIND,
        "token_or_bilinear_feature_standardization": False,
        "scalers": scaler_audits,
    }
    write_json(root / "preprocessing_audit.json", preprocessing)
    temporary = root / "artifacts" / ".temporary_tokens"
    if config["tokens"]["mode"] == "temporary" and temporary.is_dir():
        shutil.rmtree(temporary)
    summary = {
        "status": "complete",
        "mode": mode,
        "run_directory": str(root),
        "model": config["model"]["name"],
        **model_reporting(entry),
        "task": config["task"]["type"],
        "n_training_samples": len(train.sample_ids),
        "n_predictions": len(prediction_frame),
        "metrics_file": "metrics.csv",
        "predictions_file": "predictions.csv",
        "deployment_directory": "deployment",
    }
    write_json(root / "run_summary.json", summary)
    return summary
