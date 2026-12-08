#!/usr/bin/env python3
"""Run deterministic downstream heads for Figure 2 and bilinear reuse."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from common import (
    collect_software_versions,
    ensure_output_dirs,
    expression_frame_for_model,
    expression_matrix_from_frame,
    expression_gene_columns,
    file_record,
    load_config,
    load_expression_frame,
    make_inner_folds,
    output_root,
    safe_auc,
    safe_auprc,
    save_gene_order,
    seed_everything,
    write_run_status,
    write_json,
)
from model_adapters import load_adapter


CACHED_EMBEDDING_FAMILIES = {"bulkrnabert_cached", "bulkformer_cached"}


def resolve_device(cfg: dict) -> str:
    wanted = cfg["runtime"].get("device", "auto")
    if wanted != "auto":
        return wanted
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def make_logreg(c: float) -> LogisticRegression:
    return LogisticRegression(C=float(c), class_weight="balanced", solver="liblinear", max_iter=2000)


def make_random_forest(params: dict[str, Any], seed: int, n_jobs: int = 1) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_features=params.get("max_features", "sqrt"),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        max_depth=params.get("max_depth"),
        class_weight=params.get("class_weight", "balanced_subsample"),
        bootstrap=bool(params.get("bootstrap", True)),
        random_state=int(seed),
        n_jobs=int(n_jobs),
    )


def save_numpy(path: Path, arr: np.ndarray, compressed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(path, arr=arr)
    else:
        np.save(path, arr)


def save_scaler(path: Path, scaler: StandardScaler) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mean=scaler.mean_,
        scale=scaler.scale_,
        var=scaler.var_,
        n_samples_seen=np.asarray(scaler.n_samples_seen_),
    )


def stable_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sequence_sha256(values: list[Any] | np.ndarray) -> str:
    if isinstance(values, np.ndarray):
        values = values.tolist()
    return stable_sha256([str(v) for v in values])


def head_config_for_identity(cfg: dict, model_cfg: dict | None, head: str, down_cfg: dict | None) -> dict[str, Any]:
    if model_cfg is None:
        raw_cfg = dict(cfg.get("raw_baseline", {}))
        if head == "random_forest":
            return {"random_forest": raw_cfg.get("random_forest", {})}
        return {
            "logreg_c_grid": raw_cfg.get("logreg_c_grid", cfg.get("logreg_c_grid")),
            "head_feature_standardize": raw_cfg.get("head_feature_standardize", True),
        }
    if head == "trainable_attention":
        return dict(cfg.get("attention_head", {}))
    if head == "bilinear":
        return dict(cfg.get("bilinear_head", {}))
    if head == "dual_pca_logreg":
        return dict(cfg.get("dual_pca_logreg", {}))
    return {
        "downstream": dict(down_cfg or {}),
        "logreg_c_grid": (down_cfg or {}).get("logreg_c_grid", cfg.get("logreg_c_grid")),
        "head_feature_standardize": (down_cfg or {}).get("head_feature_standardize", False),
    }


def artifact_identity(
    cfg: dict,
    model_cfg: dict | None,
    head: str,
    task: pd.Series,
    fold: int,
    train_ids: list[str],
    test_ids: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    gene_order: list[str],
    down_cfg: dict | None = None,
) -> dict[str, Any]:
    model_payload = {"name": "raw_expression", "family": "raw_expression"} if model_cfg is None else {
        "name": model_cfg.get("name"),
        "family": model_cfg.get("family"),
        "checkpoint": model_cfg.get("checkpoint"),
        "manifest": model_cfg.get("manifest"),
        "model_py": model_cfg.get("model_py"),
        "cache_root": model_cfg.get("cache_root"),
        "common_gene_list": model_cfg.get("common_gene_list"),
        "gene_order_path": model_cfg.get("gene_order_path"),
        "gene_order_source": model_cfg.get("gene_order_source"),
        "expression_column_mapping": model_cfg.get("expression_column_mapping"),
        "input_preprocessing": {**cfg.get("preprocessing", {}), **model_cfg.get("input_preprocessing", {})},
    }
    payload = {
        "schema": "figure2_artifact_identity_v2",
        "seed": int(cfg["seed"]),
        "outer_k": int(cfg["outer_k"]),
        "inner_k": int(cfg["inner_k"]),
        "expression_path": cfg.get("expression_path"),
        "mutation_path": cfg.get("mutation_path"),
        "model": model_payload,
        "head": head,
        "head_config": head_config_for_identity(cfg, model_cfg, head, down_cfg),
        "task_id": str(task["task_id"]),
        "cancer": str(task["cancer"]),
        "target": str(task["target"]),
        "fold": int(fold),
        "train_ids_sha256": sequence_sha256(train_ids),
        "test_ids_sha256": sequence_sha256(test_ids),
        "y_train_sha256": sequence_sha256(y_train.astype(int)),
        "y_test_sha256": sequence_sha256(y_test.astype(int)),
        "gene_order_sha256": sequence_sha256(gene_order),
        "n_genes": int(len(gene_order)),
    }
    return {"schema": payload["schema"], "sha256": stable_sha256(payload), "payload": payload}


def identity_matches(stored: Any, expected: dict[str, Any] | None) -> bool:
    if expected is None:
        return True
    return isinstance(stored, dict) and stored.get("schema") == expected.get("schema") and stored.get("sha256") == expected.get("sha256")


def attach_artifact_identity(meta_path: Path, identity: dict[str, Any] | None) -> None:
    if identity is None:
        return
    meta = read_fit_meta(meta_path)
    if identity_matches(meta.get("artifact_identity"), identity):
        return
    meta["artifact_identity"] = identity
    write_json(meta_path, meta)


def fit_optional_scaler(
    x_train: np.ndarray,
    x_test: np.ndarray,
    enabled: bool,
    outdir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if not enabled:
        return x_train.astype(np.float32), x_test.astype(np.float32), False
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train).astype(np.float32)
    x_test_s = scaler.transform(x_test).astype(np.float32)
    if outdir is not None:
        save_scaler(outdir / "feature_scaler.npz", scaler)
    return x_train_s, x_test_s, True


def tune_logreg_c(
    x: np.ndarray,
    y: np.ndarray,
    c_grid: list[float],
    inner_k: int,
    seed: int,
    feature_standardize: bool = False,
) -> tuple[float, float]:
    if int((y == 1).sum()) < inner_k or int((y == 0).sum()) < inner_k:
        return 1.0, float("nan")
    best_c, best_auc = None, -np.inf
    for c in c_grid:
        aucs = []
        for tr, va in make_inner_folds(y, inner_k, seed):
            x_tr, x_va, _ = fit_optional_scaler(x[tr], x[va], feature_standardize)
            clf = make_logreg(c)
            clf.fit(x_tr, y[tr])
            p = clf.predict_proba(x_va)[:, 1]
            aucs.append(safe_auc(y[va], p))
        m = float(np.nanmean(aucs))
        if m > best_auc:
            best_auc = m
            best_c = float(c)
    return float(best_c), float(best_auc)


def eval_logreg_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cfg: dict,
    *,
    c_grid: list[float] | None = None,
    feature_standardize: bool = False,
    outdir: Path | None = None,
    save_feature_matrices: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    c_grid = [float(v) for v in (c_grid if c_grid is not None else cfg["logreg_c_grid"])]
    c, inner_auc = tune_logreg_c(
        x_train,
        y_train,
        c_grid,
        int(cfg["inner_k"]),
        int(cfg["seed"]),
        feature_standardize=feature_standardize,
    )
    x_fit, x_eval, scaled = fit_optional_scaler(x_train, x_test, feature_standardize, outdir)
    clf = make_logreg(c)
    clf.fit(x_fit, y_train)
    prob = clf.predict_proba(x_eval)[:, 1]
    meta = {
        "best_c": c,
        "inner_auc": inner_auc,
        "c_grid": c_grid,
        "feature_standardize": bool(scaled),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            outdir / "logreg_coefficients.npz",
            coef=clf.coef_,
            intercept=clf.intercept_,
            classes=clf.classes_,
        )
        if save_feature_matrices:
            save_numpy(outdir / "train_features.npz", x_fit, compressed=True)
            save_numpy(outdir / "test_features.npz", x_eval, compressed=True)
        write_json(outdir / "fit_meta.json", meta)
    return prob, meta


def flatten_token_feature_count(tokens: np.ndarray) -> int:
    return int(tokens.shape[1] * tokens.shape[2])


def token_flat_chunk(tokens: np.ndarray, start: int, stop: int) -> np.ndarray:
    flat = tokens.reshape(tokens.shape[0], -1)
    return np.array(flat[:, start:stop], dtype=np.float32, copy=True)


@dataclass
class DualPCA:
    mean: np.ndarray
    eigvecs: np.ndarray
    singular_values: np.ndarray
    explained_variance: np.ndarray
    train_scores: np.ndarray


def fit_dual_pca(tokens: np.ndarray, max_components: int, chunk_features: int) -> DualPCA:
    n = int(tokens.shape[0])
    p = flatten_token_feature_count(tokens)
    if n < 2:
        raise ValueError("Need at least two training samples for dual PCA")
    max_components = int(min(max_components, n - 1))
    mean = np.zeros(p, dtype=np.float32)
    for start in range(0, p, chunk_features):
        stop = min(p, start + chunk_features)
        mean[start:stop] = token_flat_chunk(tokens, start, stop).mean(axis=0)

    gram = np.zeros((n, n), dtype=np.float64)
    for start in range(0, p, chunk_features):
        stop = min(p, start + chunk_features)
        x = token_flat_chunk(tokens, start, stop)
        x -= mean[start:stop]
        gram += x @ x.T

    gram = (gram + gram.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    keep = eigvals > 1e-8
    eigvals = eigvals[keep][:max_components]
    eigvecs = eigvecs[:, keep][:, :max_components]
    if eigvals.size == 0:
        raise ValueError("Dual PCA found no non-zero components")
    singular_values = np.sqrt(eigvals)
    train_scores = eigvecs * singular_values.reshape(1, -1)
    explained = eigvals / max(n - 1, 1)
    return DualPCA(
        mean=mean,
        eigvecs=eigvecs.astype(np.float32),
        singular_values=singular_values.astype(np.float32),
        explained_variance=explained.astype(np.float32),
        train_scores=train_scores.astype(np.float32),
    )


def transform_dual_pca(train_tokens: np.ndarray, eval_tokens: np.ndarray, pca: DualPCA, chunk_features: int) -> np.ndarray:
    n_eval = int(eval_tokens.shape[0])
    n_train = int(train_tokens.shape[0])
    p = flatten_token_feature_count(train_tokens)
    if flatten_token_feature_count(eval_tokens) != p:
        raise ValueError("Train/eval token feature dimensions differ")
    cross = np.zeros((n_eval, n_train), dtype=np.float64)
    for start in range(0, p, chunk_features):
        stop = min(p, start + chunk_features)
        x_eval = token_flat_chunk(eval_tokens, start, stop)
        x_train = token_flat_chunk(train_tokens, start, stop)
        mean = pca.mean[start:stop]
        x_eval -= mean
        x_train -= mean
        cross += x_eval @ x_train.T
    denom = np.where(pca.singular_values > 1e-8, pca.singular_values, np.inf)
    return ((cross @ pca.eigvecs) / denom.reshape(1, -1)).astype(np.float32)


def tune_dual_pca_logreg(
    train_tokens: np.ndarray,
    y: np.ndarray,
    component_grid: list[int],
    c_grid: list[float],
    inner_k: int,
    seed: int,
    chunk_features: int,
) -> tuple[int, float, float, list[dict[str, Any]]]:
    if int((y == 1).sum()) < inner_k or int((y == 0).sum()) < inner_k:
        return int(min(component_grid)), float(c_grid[0]), float("nan"), []
    best_k, best_c, best_auc = None, None, -np.inf
    records = []
    for n_components in component_grid:
        k_requested = int(n_components)
        for c in c_grid:
            aucs = []
            for split_idx, (tr, va) in enumerate(make_inner_folds(y, inner_k, seed), start=1):
                max_components = min(k_requested, int(len(tr)) - 1)
                if max_components < 1:
                    continue
                pca = fit_dual_pca(train_tokens[tr], max_components=max_components, chunk_features=chunk_features)
                k = int(min(k_requested, pca.train_scores.shape[1]))
                x_tr_raw = pca.train_scores[:, :k]
                x_va_raw = transform_dual_pca(train_tokens[tr], train_tokens[va], pca, chunk_features=chunk_features)[:, :k]
                x_tr, x_va, _ = fit_optional_scaler(x_tr_raw, x_va_raw, True)
                clf = make_logreg(float(c))
                clf.fit(x_tr, y[tr])
                auc = safe_auc(y[va], clf.predict_proba(x_va)[:, 1])
                aucs.append(auc)
                records.append(
                    {
                        "n_components_requested": k_requested,
                        "n_components_used": k,
                        "c": float(c),
                        "inner_fold": split_idx,
                        "auc": auc,
                        "n_subtrain": int(len(tr)),
                        "n_validation": int(len(va)),
                    }
                )
            if not aucs:
                continue
            mean_auc = float(np.nanmean(aucs))
            if mean_auc > best_auc:
                best_k = k_requested
                best_c = float(c)
                best_auc = mean_auc
    if best_k is None or best_c is None:
        return int(min(component_grid)), float(c_grid[0]), float("nan"), records
    return int(best_k), float(best_c), float(best_auc), records


def train_dual_pca_logreg(
    train_tokens: np.ndarray,
    y_train: np.ndarray,
    test_tokens: np.ndarray,
    y_test: np.ndarray,
    cfg: dict,
    outdir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    pcfg = cfg.get("dual_pca_logreg", {})
    requested_components = [int(v) for v in pcfg.get("components", [16, 32, 64, 128])]
    c_grid = [float(v) for v in pcfg.get("c_grid", cfg.get("logreg_c_grid", [0.01, 0.1, 1.0]))]
    chunk_features = int(pcfg.get("chunk_features", 200_000))
    max_components = min(max(requested_components), int(train_tokens.shape[0]) - 1)
    pca = fit_dual_pca(train_tokens, max_components=max_components, chunk_features=chunk_features)
    test_scores = transform_dual_pca(train_tokens, test_tokens, pca, chunk_features=chunk_features)
    component_grid = sorted({int(v) for v in requested_components if int(v) <= pca.train_scores.shape[1]})
    if not component_grid:
        component_grid = [int(pca.train_scores.shape[1])]
    best_k, best_c, inner_auc, inner_records = tune_dual_pca_logreg(
        train_tokens,
        y_train,
        component_grid,
        c_grid,
        int(cfg["inner_k"]),
        int(cfg["seed"]),
        chunk_features,
    )
    best_k = int(min(best_k, pca.train_scores.shape[1]))
    x_train, x_test, _ = fit_optional_scaler(pca.train_scores[:, :best_k], test_scores[:, :best_k], True, outdir)
    clf = make_logreg(best_c)
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_test)[:, 1]
    train_prob = clf.predict_proba(x_train)[:, 1]
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outdir / "dual_pca_model.npz",
        mean=pca.mean,
        eigvecs=pca.eigvecs,
        singular_values=pca.singular_values,
        explained_variance=pca.explained_variance,
        train_scores=pca.train_scores,
        test_scores=test_scores,
    )
    np.savez_compressed(outdir / "logreg_coefficients.npz", coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_)
    save_numpy(outdir / "train_probabilities.npy", train_prob)
    save_numpy(outdir / "test_probabilities.npy", prob)
    meta = {
        "best_n_components": int(best_k),
        "best_c": float(best_c),
        "inner_auc": inner_auc,
        "components_requested": requested_components,
        "component_grid_used": component_grid,
        "c_grid": c_grid,
        "chunk_features": chunk_features,
        "feature_standardize": True,
        "pca_tuning_strategy": "nested_inner_cv_refit_pca_on_each_inner_subtrain",
        "inner_records": inner_records,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_token_genes": int(train_tokens.shape[1]),
        "token_dim": int(train_tokens.shape[2]),
    }
    write_json(outdir / "fit_meta.json", meta)
    return prob, meta


def tune_random_forest(
    x: np.ndarray,
    y: np.ndarray,
    param_grid: list[dict[str, Any]],
    inner_k: int,
    seed: int,
    n_jobs: int = 1,
) -> tuple[dict[str, Any], float]:
    if int((y == 1).sum()) < inner_k or int((y == 0).sum()) < inner_k:
        return dict(param_grid[0]), float("nan")
    best_params, best_auc = None, -np.inf
    for grid_idx, params in enumerate(param_grid):
        aucs = []
        for split_idx, (tr, va) in enumerate(make_inner_folds(y, inner_k, seed)):
            clf = make_random_forest(params, seed + 1000 * grid_idx + split_idx, n_jobs=n_jobs)
            clf.fit(x[tr], y[tr])
            p = clf.predict_proba(x[va])[:, 1]
            aucs.append(safe_auc(y[va], p))
        m = float(np.nanmean(aucs))
        if m > best_auc:
            best_auc = m
            best_params = dict(params)
    if best_params is None:
        best_params = dict(param_grid[0])
    return best_params, float(best_auc)


def eval_random_forest_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cfg: dict,
    *,
    rf_cfg: dict[str, Any],
    outdir: Path | None = None,
    feature_names: list[str] | None = None,
    save_feature_matrices: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    param_grid = [dict(p) for p in rf_cfg.get("param_grid", [])]
    if not param_grid:
        raise ValueError("random_forest.param_grid must contain at least one parameter set")
    n_jobs = int(rf_cfg.get("n_jobs", 1))
    best_params, inner_auc = tune_random_forest(
        x_train,
        y_train,
        param_grid,
        int(cfg["inner_k"]),
        int(cfg["seed"]),
        n_jobs=n_jobs,
    )
    clf = make_random_forest(best_params, int(cfg["seed"]), n_jobs=n_jobs)
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_test)[:, 1]
    train_prob = clf.predict_proba(x_train)[:, 1]
    meta = {
        "best_params": best_params,
        "inner_auc": inner_auc,
        "param_grid": param_grid,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": int(x_train.shape[1]),
        "seed": int(cfg["seed"]),
    }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        save_numpy(outdir / "train_probabilities.npy", train_prob)
        save_numpy(outdir / "test_probabilities.npy", prob)
        if save_feature_matrices:
            save_numpy(outdir / "train_features.npz", x_train, compressed=True)
            save_numpy(outdir / "test_features.npz", x_test, compressed=True)
        if bool(rf_cfg.get("save_feature_importances", True)):
            payload = {"feature_importances": clf.feature_importances_.astype(np.float32)}
            if feature_names is not None:
                payload["feature_names"] = np.asarray(feature_names, dtype=str)
            np.savez_compressed(outdir / "feature_importances.npz", **payload)
        if bool(rf_cfg.get("save_model_pickle", False)):
            import pickle

            with open(outdir / "random_forest_model.pkl", "wb") as f:
                pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)
        write_json(outdir / "fit_meta.json", meta)
    return prob, meta


def prepare_fold_expression(
    cfg: dict,
    expr_frame: pd.DataFrame,
    patient_train: list[str],
    patient_test: list[str],
    gene_order: list[str],
    preprocessing: dict[str, Any] | None = None,
    scaler_outdir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pre = dict(cfg.get("preprocessing", {}))
    if preprocessing:
        pre.update(preprocessing)
    fill = float(pre.get("fill_missing_model_genes", cfg["preprocessing"].get("fill_missing_model_genes", 0.0)))
    all_ids = patient_train + patient_test
    x_df = expression_matrix_from_frame(expr_frame, all_ids, gene_order, fill_missing=fill)
    x = x_df.to_numpy(dtype=np.float32)
    if pre.get("apply_log1p", True):
        if np.nanmin(x) <= -1:
            raise ValueError("Cannot apply log1p to expression values <= -1")
        x = np.log1p(x)
    x_train = x[: len(patient_train)]
    x_test = x[len(patient_train) :]
    standardize = bool(pre.get("standardize_model_input", True))
    if standardize:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        if scaler_outdir is not None:
            save_scaler(scaler_outdir / "model_input_scaler.npz", scaler)
    meta = {
        "apply_log1p": bool(pre.get("apply_log1p", True)),
        "standardize_model_input": standardize,
        "fill_missing": fill,
        "n_genes": int(len(gene_order)),
    }
    if scaler_outdir is not None:
        write_json(scaler_outdir / "model_input_preprocessing.json", meta)
    return x_train.astype(np.float32), x_test.astype(np.float32), meta


def write_sample_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n")


def write_fold_labels(path: Path, train_ids: list[str], y_train: np.ndarray, test_ids: list[str], y_test: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [{"split": "train", "patient_id": pid, "y": int(y)} for pid, y in zip(train_ids, y_train)]
        + [{"split": "test", "patient_id": pid, "y": int(y)} for pid, y in zip(test_ids, y_test)]
    )
    df.to_csv(path, index=False)


def get_downstream_cfg(cfg: dict, model_cfg: dict | None = None) -> dict[str, Any]:
    if model_cfg is None:
        return dict(cfg.get("raw_baseline", {}))
    return dict(model_cfg.get("downstream", {}))


def batched_head_inference(model, tokens, cfg, forward, indices=None):
    import torch

    device = next(model.parameters()).device
    if indices is None:
        indices = np.arange(len(tokens))
    batch_size = int(cfg["runtime"]["head_inference_batch_size"])
    batches = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            xb = torch.from_numpy(tokens[selected].astype(np.float32)).to(device)
            batches.append(tuple(value.cpu().numpy() for value in forward(xb)))
    return tuple(np.concatenate(parts, axis=0) for parts in zip(*batches, strict=True))


def train_attention_head(
    train_tokens,
    y_train,
    test_tokens,
    y_test,
    cfg,
    outdir: Path,
    *,
    seed: int,
    train_ids: list[str] | None = None,
    test_ids: list[str] | None = None,
):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seed_everything(seed, cfg["runtime"].get("deterministic_algorithms", True), require_torch=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hcfg = cfg["attention_head"]

    class AttentionClassifier(nn.Module):
        def __init__(self, d_model: int):
            super().__init__()
            hidden = int(hcfg.get("hidden_dim", 128))
            self.score = nn.Sequential(nn.Linear(d_model, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.head = nn.Linear(d_model, 1)

        def pool(self, x):
            logits = self.score(x).squeeze(-1)
            weights = torch.softmax(logits, dim=1)
            pooled = torch.einsum("bg,bgd->bd", weights, x)
            return pooled, weights

        def forward(self, x):
            pooled, weights = self.pool(x)
            return self.head(pooled).squeeze(-1), pooled, weights

    def fit_attention(train_idx: np.ndarray, val_idx: np.ndarray | None, epochs: int, run_seed: int):
        seed_everything(run_seed, cfg["runtime"].get("deterministic_algorithms", True), require_torch=True)
        model = AttentionClassifier(train_tokens.shape[2]).to(device)
        pos = float((y_train[train_idx] == 1).sum())
        neg = float((y_train[train_idx] == 0).sum())
        pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(model.parameters(), lr=float(hcfg["lr"]), weight_decay=float(hcfg["weight_decay"]))
        xsub = torch.arange(len(train_idx))
        ysub = torch.from_numpy(y_train[train_idx].astype(np.float32))
        gen = torch.Generator()
        gen.manual_seed(run_seed)
        loader = DataLoader(TensorDataset(xsub, ysub), batch_size=int(hcfg["batch_size"]), shuffle=True, generator=gen)

        best_auc = -np.inf
        best_epoch = 0
        best_state = None
        bad_epochs = 0
        history = []
        for epoch in range(1, int(epochs) + 1):
            model.train()
            for indices, yb in loader:
                xb = torch.from_numpy(train_tokens[train_idx[indices.numpy()]].astype(np.float32)).to(device)
                yb = yb.to(device)
                logits, _, _ = model(xb)
                loss = criterion(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            val_auc = None
            if val_idx is not None:
                model.eval()
                (val_prob,) = batched_head_inference(
                    model, train_tokens, cfg, lambda xb: (torch.sigmoid(model(xb)[0]),), val_idx
                )
                val_auc = safe_auc(y_train[val_idx], val_prob)
                score = -np.inf if np.isnan(val_auc) else val_auc
                if score > best_auc:
                    best_auc = score
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                if bad_epochs >= int(hcfg.get("patience", 5)):
                    history.append({"epoch": epoch, "val_auc": val_auc})
                    break
            history.append({"epoch": epoch, "val_auc": val_auc})

        if best_state is not None:
            model.load_state_dict(best_state)
        if best_epoch == 0:
            best_epoch = int(epochs)
        return model, best_auc, best_epoch, history

    inner_records = []
    best_epochs = []
    for inner_idx, (sub_idx, val_idx) in enumerate(make_inner_folds(y_train, int(cfg["inner_k"]), seed), start=1):
        _, val_auc, best_epoch, history = fit_attention(
            sub_idx,
            val_idx,
            int(hcfg["epochs"]),
            seed + 1000 * inner_idx,
        )
        best_epochs.append(int(best_epoch))
        inner_records.append(
            {
                "inner_fold": inner_idx,
                "best_val_auc": None if val_auc == -np.inf else float(val_auc),
                "best_epoch": int(best_epoch),
                "n_subtrain": int(len(sub_idx)),
                "n_validation": int(len(val_idx)),
                "subtrain_indices": [int(i) for i in sub_idx],
                "validation_indices": [int(i) for i in val_idx],
                "history": history,
            }
        )

    final_epochs = int(np.median(best_epochs)) if best_epochs else int(hcfg["epochs"])
    final_epochs = max(1, min(final_epochs, int(hcfg["epochs"])))
    all_train_idx = np.arange(len(y_train))
    model, _, _, final_history = fit_attention(all_train_idx, None, final_epochs, seed + 9999)

    def predict(xb):
        logits, pooled, weights = model(xb)
        return torch.sigmoid(logits), pooled, weights.to(torch.float16)

    model.eval()
    train_prob, train_pooled_np, train_weights_np = batched_head_inference(model, train_tokens, cfg, predict)
    prob, test_pooled_np, test_weights_np = batched_head_inference(model, test_tokens, cfg, predict)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), outdir / "attention_state.pt")
    save_numpy(outdir / "train_attention_pooled.npy", train_pooled_np)
    save_numpy(outdir / "test_attention_pooled.npy", test_pooled_np)
    save_numpy(outdir / "train_attention_weights.npy", train_weights_np)
    save_numpy(outdir / "test_attention_weights.npy", test_weights_np)
    save_numpy(outdir / "train_probabilities.npy", train_prob)
    save_numpy(outdir / "test_probabilities.npy", prob)
    inner_val_aucs = [r["best_val_auc"] for r in inner_records if r["best_val_auc"] is not None]
    meta = {
        "seed": seed,
        "validation_strategy": "inner_cv_select_median_best_epoch_then_refit_all_outer_train",
        "epochs_ran": final_epochs,
        "selected_final_epochs": final_epochs,
        "mean_inner_val_auc": float(np.nanmean(inner_val_aucs)) if inner_val_aucs else None,
        "patience": int(hcfg.get("patience", 5)),
        "hidden_dim": int(hcfg.get("hidden_dim", 128)),
        "inner_folds": inner_records,
        "final_train_history": final_history,
    }
    if train_ids is not None and test_ids is not None:
        write_json(
            outdir / "split_ids.json",
            {
                "inner_folds": [
                    {
                        "inner_fold": rec["inner_fold"],
                        "subtrain_patient_ids": [train_ids[int(i)] for i in rec["subtrain_indices"]],
                        "validation_patient_ids": [train_ids[int(i)] for i in rec["validation_indices"]],
                    }
                    for rec in inner_records
                ],
                "final_train_patient_ids": train_ids,
                "test_patient_ids": test_ids,
            },
        )
    write_json(outdir / "fit_meta.json", meta)
    return prob, meta


def train_bilinear(train_tokens, y_train, test_tokens, y_test, cfg, outdir: Path):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seed_everything(cfg["seed"], cfg["runtime"].get("deterministic_algorithms", True), require_torch=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bcfg = cfg["bilinear_head"]

    class BilinearClassifier(nn.Module):
        def __init__(self, n_genes: int, d_model: int, rank: int):
            super().__init__()
            self.U = nn.Parameter(torch.randn(n_genes, rank) * 0.01)
            self.V = nn.Parameter(torch.randn(d_model, rank) * 0.01)
            self.head = nn.Linear(rank, 1)

        def features(self, x):
            tmp = torch.einsum("bgd,dr->bgr", x, self.V)
            return torch.einsum("bgr,gr->br", tmp, self.U)

        def forward(self, x):
            return self.head(self.features(x)).squeeze(-1)

    def fit_eval(rank: int, lr: float, tr_idx, va_idx, epochs: int) -> float:
        model = BilinearClassifier(train_tokens.shape[1], train_tokens.shape[2], rank).to(device)
        pos = float((y_train[tr_idx] == 1).sum())
        neg = float((y_train[tr_idx] == 0).sum())
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], device=device))
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(bcfg["weight_decay"]))
        xtr = torch.arange(len(tr_idx))
        ytr = torch.from_numpy(y_train[tr_idx].astype(np.float32))
        gen = torch.Generator()
        gen.manual_seed(int(cfg["seed"]) + int(rank))
        loader = DataLoader(TensorDataset(xtr, ytr), batch_size=int(bcfg["batch_size"]), shuffle=True, generator=gen)
        for _ in range(epochs):
            model.train()
            for indices, yb in loader:
                xb = torch.from_numpy(train_tokens[tr_idx[indices.numpy()]].astype(np.float32)).to(device)
                yb = yb.to(device)
                loss = criterion(model(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        (prob,) = batched_head_inference(
            model, train_tokens, cfg, lambda xb: (torch.sigmoid(model(xb)),), va_idx
        )
        return safe_auc(y_train[va_idx], prob)

    best, best_auc = None, -np.inf
    for params in bcfg["param_grid"]:
        aucs = []
        for tr, va in make_inner_folds(y_train, int(cfg["inner_k"]), int(cfg["seed"])):
            aucs.append(fit_eval(int(params["rank"]), float(params["lr"]), tr, va, int(bcfg["inner_epochs"])))
        m = float(np.nanmean(aucs))
        if m > best_auc:
            best_auc = m
            best = dict(params)

    if best is None:
        raise ValueError("No bilinear candidate produced a finite inner-fold AUROC")
    model = BilinearClassifier(train_tokens.shape[1], train_tokens.shape[2], int(best["rank"])).to(device)
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], device=device))
    opt = torch.optim.Adam(model.parameters(), lr=float(best["lr"]), weight_decay=float(bcfg["weight_decay"]))
    xtr = torch.arange(len(train_tokens))
    ytr = torch.from_numpy(y_train.astype(np.float32))
    gen = torch.Generator()
    gen.manual_seed(int(cfg["seed"]) + int(best["rank"]))
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=int(bcfg["batch_size"]), shuffle=True, generator=gen)
    for _ in range(int(bcfg["final_epochs"])):
        model.train()
        for indices, yb in loader:
            xb = torch.from_numpy(train_tokens[indices.numpy()].astype(np.float32)).to(device)
            yb = yb.to(device)
            loss = criterion(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def predict(xb):
        features = model.features(xb)
        return torch.sigmoid(model.head(features).squeeze(-1)), features

    model.eval()
    train_prob, train_phi = batched_head_inference(model, train_tokens, cfg, predict)
    prob, test_phi = batched_head_inference(model, test_tokens, cfg, predict)

    outdir.mkdir(parents=True, exist_ok=True)
    save_numpy(outdir / "U.npy", model.U.detach().cpu().numpy())
    save_numpy(outdir / "V.npy", model.V.detach().cpu().numpy())
    save_numpy(outdir / "head_weight.npy", model.head.weight.detach().cpu().numpy())
    save_numpy(outdir / "head_bias.npy", model.head.bias.detach().cpu().numpy())
    save_numpy(outdir / "train_bilinear_features.npy", train_phi)
    save_numpy(outdir / "test_bilinear_features.npy", test_phi)
    save_numpy(outdir / "train_probabilities.npy", train_prob)
    save_numpy(outdir / "test_probabilities.npy", prob)
    write_json(outdir / "fit_meta.json", {"best_params": best, "inner_auc": best_auc, "seed": cfg["seed"]})
    return prob, best, best_auc


def cached_embedding_path(model_cfg: dict, cancer: str) -> Path:
    if model_cfg.get("cache_file_template"):
        rel = model_cfg["cache_file_template"].format(cancer=cancer, cancer_lower=cancer.lower())
        return Path(model_cfg["cache_root"]) / rel
    suffix = model_cfg.get("cache_file_suffix") or model_cfg["family"].replace("_cached", "")
    return Path(model_cfg["cache_root"]) / cancer / f"{cancer}_{suffix}_embeddings.csv"


def load_cached_features(model_cfg: dict, cancer: str, patient_ids: list[str]) -> np.ndarray:
    path = cached_embedding_path(model_cfg, cancer)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "patient_id" not in df.columns:
        if "barcode" not in df.columns:
            raise ValueError(f"{path} must contain patient_id or barcode")
        df["patient_id"] = df["barcode"].astype(str).str[:12]
    else:
        df["patient_id"] = df["patient_id"].astype(str).str[:12]
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError(f"{path} does not contain emb_* columns")
    df = df.drop_duplicates("patient_id", keep="first").set_index("patient_id")
    return df.loc[patient_ids, emb_cols].to_numpy(dtype=np.float32)


def metric_row(model: str, head: str, task: pd.Series, fold: int, y: np.ndarray, prob: np.ndarray, extra: dict) -> dict:
    row = {
        "model": model,
        "head": head,
        "task_id": task["task_id"],
        "cancer": task["cancer"],
        "target": task["target"],
        "fold": fold,
        "n_test": int(len(y)),
        "n_pos_test": int((y == 1).sum()),
        "n_neg_test": int((y == 0).sum()),
        "auc": safe_auc(y, prob),
        "auprc": safe_auprc(y, prob),
    }
    row.update(extra)
    return row


def prediction_rows(model: str, head: str, task: pd.Series, fold: int, patient_ids: list[str], y: np.ndarray, prob: np.ndarray):
    for pid, yy, pp in zip(patient_ids, y, prob):
        yield {
            "model": model,
            "head": head,
            "task_id": task["task_id"],
            "cancer": task["cancer"],
            "target": task["target"],
            "fold": fold,
            "patient_id": pid,
            "y": int(yy),
            "probability": float(pp),
        }


def write_test_predictions(path: Path, patient_ids: list[str], y: np.ndarray, prob: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"patient_id": patient_ids, "y": y.astype(int), "probability": prob.astype(float)}).to_csv(path, index=False)


def read_fit_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def load_existing_prediction(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    return df["patient_id"].astype(str).tolist(), df["y"].to_numpy(dtype=np.int64), df["probability"].to_numpy(dtype=float)


def read_id_file(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def context_root_before(path: Path, marker: str) -> Path | None:
    parts = path.parts
    if marker not in parts:
        return None
    idx = parts.index(marker)
    if idx == 0:
        return Path(".")
    return Path(*parts[:idx])


def legacy_context_dirs(pred_path: Path, expected_identity: dict[str, Any]) -> list[Path]:
    payload = expected_identity.get("payload", {}) if isinstance(expected_identity, dict) else {}
    model = str(payload.get("model", {}).get("name", ""))
    task_id = str(payload.get("task_id", ""))
    fold = int(payload.get("fold", -1))
    fold_name = f"fold_{fold}"
    dirs: list[Path] = []

    root = context_root_before(pred_path, "embeddings")
    if root is not None:
        dirs.append(root / "embeddings" / model / task_id / fold_name)
    root = context_root_before(pred_path, "bilinear")
    if root is not None:
        dirs.append(root / "bilinear" / model / task_id / fold_name)
        dirs.append(root / "embeddings" / model / task_id / fold_name)
    root = context_root_before(pred_path, "artifacts")
    if root is not None:
        dirs.append(root / "artifacts" / model / task_id / fold_name)

    out: list[Path] = []
    seen: set[str] = set()
    for path in dirs:
        key = str(path)
        if key not in seen:
            out.append(path)
            seen.add(key)
    return out


def labels_context_matches(path: Path, payload: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    try:
        labels = pd.read_csv(path)
    except Exception:
        return False
    required = {"split", "patient_id", "y"}
    if not required.issubset(labels.columns):
        return False
    for split in ["train", "test"]:
        rows = labels[labels["split"].eq(split)]
        if rows.empty:
            return False
        if sequence_sha256(rows["patient_id"].astype(str).tolist()) != payload.get(f"{split}_ids_sha256"):
            return False
        if sequence_sha256(rows["y"].astype(int).tolist()) != payload.get(f"y_{split}_sha256"):
            return False
    return True


def legacy_artifact_context_matches(pred_path: Path, expected_identity: dict[str, Any]) -> bool:
    payload = expected_identity.get("payload", {}) if isinstance(expected_identity, dict) else {}
    model = str(payload.get("model", {}).get("name", ""))
    context_dirs = legacy_context_dirs(pred_path, expected_identity)
    if not context_dirs:
        return False

    sample_context_ok = False
    labels_ok = False
    gene_order_ok = model == "raw_expression"
    for ctx in context_dirs:
        train_ids = read_id_file(ctx / "train_sample_ids.txt")
        test_ids = read_id_file(ctx / "test_sample_ids.txt")
        if train_ids is not None and test_ids is not None:
            sample_context_ok = (
                sequence_sha256(train_ids) == payload.get("train_ids_sha256")
                and sequence_sha256(test_ids) == payload.get("test_ids_sha256")
            )
        labels_ok = labels_ok or labels_context_matches(ctx / "labels.csv", payload)
        gene_path = ctx / "gene_order.txt"
        if gene_path.exists():
            genes = read_id_file(gene_path) or []
            gene_order_ok = (
                len(genes) == int(payload.get("n_genes", -1))
                and sequence_sha256(genes) == payload.get("gene_order_sha256")
            )
        root = context_root_before(ctx, "embeddings")
        if root is not None:
            manifest_gene_path = root / "manifest" / "model_gene_orders" / f"{model}.txt"
            if manifest_gene_path.exists():
                genes = read_id_file(manifest_gene_path) or []
                gene_order_ok = (
                    len(genes) == int(payload.get("n_genes", -1))
                    and sequence_sha256(genes) == payload.get("gene_order_sha256")
                )
        if sample_context_ok and labels_ok and gene_order_ok:
            return True
    return False


def prediction_complete(
    path: Path,
    expected_patient_ids: list[str] | None = None,
    expected_y: np.ndarray | None = None,
    fit_meta_path: Path | None = None,
    expected_identity: dict[str, Any] | None = None,
) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        df = pd.read_csv(path)
    except Exception:
        return False
    required = {"patient_id", "y", "probability"}
    if not required.issubset(df.columns) or df.empty:
        return False
    if expected_patient_ids is None:
        return True
    observed = df["patient_id"].astype(str).tolist()
    expected = [str(pid) for pid in expected_patient_ids]
    if observed != expected:
        return False
    if expected_y is not None and df["y"].astype(int).tolist() != [int(v) for v in expected_y]:
        return False
    if expected_identity is not None and fit_meta_path is not None:
        if not fit_meta_path.exists():
            return False
        stored = read_fit_meta(fit_meta_path).get("artifact_identity")
        if stored is None:
            if not legacy_artifact_context_matches(path, expected_identity):
                return False
        elif not identity_matches(stored, expected_identity):
            return False
    return True


def append_existing_prediction(
    *,
    metrics: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    model: str,
    head: str,
    task: pd.Series,
    fold: int,
    pred_path: Path,
    fit_meta_path: Path | None = None,
    expected_identity: dict[str, Any] | None = None,
) -> None:
    patient_ids, y_test, prob = load_existing_prediction(pred_path)
    raw_extra = read_fit_meta(fit_meta_path) if fit_meta_path is not None else {}
    if fit_meta_path is not None and expected_identity is not None and raw_extra.get("artifact_identity") is None:
        raw_extra["artifact_identity"] = expected_identity
        raw_extra["legacy_identity_backfilled"] = True
        raw_extra["legacy_identity_backfill_reason"] = "validated_sample_label_gene_context"
        write_json(fit_meta_path, raw_extra)
    raw_extra = {k: v for k, v in raw_extra.items() if k != "artifact_identity"}
    if head == "trainable_attention":
        extra = {
            "inner_auc": raw_extra.get("mean_inner_val_auc"),
            "selected_final_epochs": raw_extra.get("selected_final_epochs"),
            "validation_strategy": raw_extra.get("validation_strategy"),
        }
    elif head == "bilinear":
        extra = {
            "best_params": raw_extra.get("best_params"),
            "inner_auc": raw_extra.get("inner_auc"),
        }
    elif head == "dual_pca_logreg":
        extra = {
            "best_n_components": raw_extra.get("best_n_components"),
            "best_c": raw_extra.get("best_c"),
            "inner_auc": raw_extra.get("inner_auc"),
            "component_grid_used": raw_extra.get("component_grid_used"),
        }
    else:
        extra = raw_extra
    if "best_params" in extra and isinstance(extra["best_params"], dict):
        best = extra["best_params"]
        if "rank" in best:
            extra["best_rank"] = best["rank"]
        if "lr" in best:
            extra["best_lr"] = best["lr"]
    extra["resumed_from_artifact"] = True
    metrics.append(metric_row(model, head, task, int(fold), y_test, prob, extra))
    preds.extend(prediction_rows(model, head, task, int(fold), patient_ids, y_test, prob))


def write_metric_outputs(root: Path, model: str, metrics: list[dict[str, Any]], preds: list[dict[str, Any]]) -> None:
    outdir = root / "metrics" / model
    outdir.mkdir(parents=True, exist_ok=True)
    metric_df = pd.DataFrame(metrics)
    pred_df = pd.DataFrame(preds)
    if metric_df.empty:
        metric_df = pd.DataFrame(
            columns=[
                "model",
                "head",
                "task_id",
                "cancer",
                "target",
                "fold",
                "n_test",
                "n_pos_test",
                "n_neg_test",
                "auc",
                "auprc",
            ]
        )
    else:
        metric_df = metric_df.drop_duplicates(["model", "head", "task_id", "fold"], keep="last")
    if pred_df.empty:
        pred_df = pd.DataFrame(columns=["model", "head", "task_id", "cancer", "target", "fold", "patient_id", "y", "probability"])
    else:
        pred_df = pred_df.drop_duplicates(["model", "head", "task_id", "fold", "patient_id"], keep="last")
    metric_df.to_csv(outdir / "fold_metrics.csv", index=False)
    pred_df.to_csv(outdir / "predictions.csv", index=False)


def log_status(root: Path, **payload: Any) -> None:
    write_run_status(root, payload)
    msg = " | ".join(f"{k}={v}" for k, v in payload.items())
    print(f"[STATUS] {msg}", flush=True)


def strip_ensg_version(value: str) -> str:
    value = str(value).strip()
    if value.startswith("ENSG") and "." in value:
        return value.split(".", 1)[0]
    return value


def load_bulkrnabert_gene_order(common_gene_list: str | Path) -> list[str]:
    with open(common_gene_list, "r") as f:
        return [strip_ensg_version(line) for line in f if line.strip()]


def load_cached_gene_order(model_cfg: dict[str, Any]) -> list[str]:
    if model_cfg.get("common_gene_list"):
        return load_bulkrnabert_gene_order(model_cfg["common_gene_list"])
    if model_cfg.get("gene_info_csv"):
        col = model_cfg.get("gene_info_column", "ensg_id")
        return pd.read_csv(model_cfg["gene_info_csv"], usecols=[col])[col].astype(str).tolist()
    if model_cfg.get("gene_order_path"):
        with open(model_cfg["gene_order_path"], "r") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def write_cached_embedding_provenance(root: Path, model_cfg: dict[str, Any], folds: pd.DataFrame) -> None:
    gene_order = load_cached_gene_order(model_cfg)
    save_gene_order(root / "manifest" / "model_gene_orders" / f"{model_cfg['name']}.txt", gene_order)
    cancers = sorted(folds["cancer"].astype(str).unique().tolist())
    cache_files = {}
    source_files = {}
    for cancer in cancers:
        cache_path = cached_embedding_path(model_cfg, cancer)
        cache_files[cancer] = file_record(cache_path)
        source_template = model_cfg.get("embedding_source_template")
        if source_template:
            source_files[cancer] = file_record(
                source_template.format(cancer=cancer, cancer_lower=cancer.lower()),
                include_sha256=False,
            )
    provenance_files = {}
    for key in [
        "common_gene_list",
        "gene_info_csv",
        "checkpoint",
        "model_config",
        "graph_path",
        "graph_weights_path",
        "gene_embedding_path",
        "interested_gene_list",
        "embedding_script",
    ]:
        if model_cfg.get(key):
            provenance_files[key] = file_record(
                model_cfg[key],
                include_sha256=key in {"embedding_script", "model_config"},
            )
    write_json(
        root / "manifest" / "model_provenance" / f"{model_cfg['name']}.json",
        {
            "model": model_cfg["name"],
            "family": model_cfg["family"],
            "cache_root": model_cfg["cache_root"],
            "files": provenance_files,
            "checkpoint_dir": file_record(model_cfg["checkpoint_dir"], include_sha256=False)
            if model_cfg.get("checkpoint_dir")
            else None,
            "embedding_source_template": model_cfg.get("embedding_source_template"),
            "embedding_source": model_cfg.get("embedding_source"),
            "gene_order_normalization": model_cfg.get("gene_order_normalization"),
            "aggregation": model_cfg.get("aggregation"),
            "fill_missing_value": model_cfg.get("fill_missing_value"),
            "mask_prob_policy": model_cfg.get("mask_prob_policy"),
            "conda_env": model_cfg.get("conda_env"),
            "n_common_genes": len(gene_order),
            "cache_files_by_cancer": cache_files,
            "source_files_by_cancer": source_files,
        },
    )


def run_raw_baseline(cfg: dict, task_panel: pd.DataFrame, folds: pd.DataFrame, expression_genes: list[str], expr_frame: pd.DataFrame):
    root = output_root(cfg)
    metrics, preds = [], []
    raw_cfg = get_downstream_cfg(cfg, None)
    rf_cfg = dict(raw_cfg.get("random_forest", {}))
    rf_enabled = bool(rf_cfg.get("enabled", False))
    save_features = bool(raw_cfg.get("save_feature_matrices", False))
    log_status(root, stage="downstream", model="raw_expression", status="start", n_tasks=len(task_panel))
    for _, task in task_panel.iterrows():
        task_folds = folds[folds["task_id"].eq(task["task_id"])]
        log_status(root, stage="downstream", model="raw_expression", task_id=task["task_id"], status="task_start")
        for fold in sorted(task_folds["fold"].unique()):
            test = task_folds[task_folds["fold"].eq(fold)].sort_values("patient_id")
            train = task_folds[~task_folds["fold"].eq(fold)].sort_values("patient_id")
            fold_dir = root / "artifacts" / "raw_expression" / task["task_id"] / f"fold_{int(fold)}"
            train_ids = train["patient_id"].tolist()
            test_ids = test["patient_id"].tolist()
            y_train = train["y"].to_numpy(dtype=np.int64)
            y_test = test["y"].to_numpy(dtype=np.int64)
            logreg_pred = fold_dir / "test_predictions.csv"
            rf_dir = fold_dir / "random_forest"
            rf_pred = rf_dir / "test_predictions.csv"
            logreg_identity = artifact_identity(
                cfg, None, "logreg", task, int(fold), train_ids, test_ids, y_train, y_test, expression_genes, raw_cfg
            )
            rf_identity = artifact_identity(
                cfg, None, "random_forest", task, int(fold), train_ids, test_ids, y_train, y_test, expression_genes, raw_cfg
            )

            logreg_done = prediction_complete(
                logreg_pred,
                test_ids,
                y_test,
                fold_dir / "logreg" / "fit_meta.json",
                logreg_identity,
            )
            rf_done = (not rf_enabled) or prediction_complete(
                rf_pred,
                test_ids,
                y_test,
                rf_dir / "fit_meta.json",
                rf_identity,
            )
            if logreg_done and rf_done:
                append_existing_prediction(
                    metrics=metrics,
                    preds=preds,
                    model="raw_expression",
                    head="logreg",
                    task=task,
                    fold=int(fold),
                    pred_path=logreg_pred,
                    fit_meta_path=fold_dir / "logreg" / "fit_meta.json",
                    expected_identity=logreg_identity,
                )
                if rf_enabled:
                    append_existing_prediction(
                        metrics=metrics,
                        preds=preds,
                        model="raw_expression",
                        head="random_forest",
                        task=task,
                        fold=int(fold),
                        pred_path=rf_pred,
                        fit_meta_path=rf_dir / "fit_meta.json",
                        expected_identity=rf_identity,
                    )
                write_metric_outputs(root, "raw_expression", metrics, preds)
                log_status(
                    root,
                    stage="downstream",
                    model="raw_expression",
                    task_id=task["task_id"],
                    fold=int(fold),
                    status="reused",
                )
                continue

            x_train, x_test, _ = prepare_fold_expression(
                cfg,
                expr_frame,
                train_ids,
                test_ids,
                expression_genes,
                preprocessing={"standardize_model_input": False},
                scaler_outdir=fold_dir / "preprocessing",
            )
            write_sample_ids(fold_dir / "train_sample_ids.txt", train_ids)
            write_sample_ids(fold_dir / "test_sample_ids.txt", test_ids)
            write_fold_labels(fold_dir / "labels.csv", train_ids, y_train, test_ids, y_test)

            if logreg_done:
                append_existing_prediction(
                    metrics=metrics,
                    preds=preds,
                    model="raw_expression",
                    head="logreg",
                    task=task,
                    fold=int(fold),
                    pred_path=logreg_pred,
                    fit_meta_path=fold_dir / "logreg" / "fit_meta.json",
                    expected_identity=logreg_identity,
                )
            else:
                prob, extra = eval_logreg_head(
                    x_train,
                    y_train,
                    x_test,
                    y_test,
                    cfg,
                    c_grid=raw_cfg.get("logreg_c_grid"),
                    feature_standardize=bool(raw_cfg.get("head_feature_standardize", True)),
                    outdir=fold_dir / "logreg",
                    save_feature_matrices=save_features,
                )
                write_test_predictions(logreg_pred, test_ids, y_test, prob)
                write_test_predictions(fold_dir / "logreg" / "test_predictions.csv", test_ids, y_test, prob)
                attach_artifact_identity(fold_dir / "logreg" / "fit_meta.json", logreg_identity)
                metrics.append(metric_row("raw_expression", "logreg", task, int(fold), y_test, prob, extra))
                preds.extend(prediction_rows("raw_expression", "logreg", task, int(fold), test_ids, y_test, prob))

            if rf_enabled:
                if prediction_complete(rf_pred, test_ids, y_test, rf_dir / "fit_meta.json", rf_identity):
                    append_existing_prediction(
                        metrics=metrics,
                        preds=preds,
                        model="raw_expression",
                        head="random_forest",
                        task=task,
                        fold=int(fold),
                        pred_path=rf_pred,
                        fit_meta_path=rf_dir / "fit_meta.json",
                        expected_identity=rf_identity,
                    )
                    write_metric_outputs(root, "raw_expression", metrics, preds)
                    continue
                rf_prob, rf_extra = eval_random_forest_head(
                    x_train,
                    y_train,
                    x_test,
                    y_test,
                    cfg,
                    rf_cfg=rf_cfg,
                    outdir=rf_dir,
                    feature_names=expression_genes,
                    save_feature_matrices=save_features,
                )
                write_test_predictions(rf_pred, test_ids, y_test, rf_prob)
                attach_artifact_identity(rf_dir / "fit_meta.json", rf_identity)
                metrics.append(metric_row("raw_expression", "random_forest", task, int(fold), y_test, rf_prob, rf_extra))
                preds.extend(prediction_rows("raw_expression", "random_forest", task, int(fold), test_ids, y_test, rf_prob))
            write_metric_outputs(root, "raw_expression", metrics, preds)
            log_status(
                root,
                stage="downstream",
                model="raw_expression",
                task_id=task["task_id"],
                fold=int(fold),
                status="complete",
            )
    write_metric_outputs(root, "raw_expression", metrics, preds)
    log_status(root, stage="downstream", model="raw_expression", status="done")


def run_model(
    cfg: dict,
    model_cfg: dict,
    task_panel: pd.DataFrame,
    folds: pd.DataFrame,
    expression_genes: list[str],
    expr_frame: pd.DataFrame,
    device: str,
):
    root = output_root(cfg)
    name = model_cfg["name"]
    metrics, preds, missing = [], [], []
    adapter = None
    model_expr_frame = expr_frame
    down_cfg = get_downstream_cfg(cfg, model_cfg)
    log_status(root, stage="downstream", model=name, status="start", n_tasks=len(task_panel))
    if bool(model_cfg.get("supports_tokens", False)) and not str(device).startswith("cuda"):
        raise RuntimeError(
            f"{name}: token model downstream run requires a visible CUDA device; "
            f"resolved device={device!r}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if model_cfg["family"] in CACHED_EMBEDDING_FAMILIES:
        write_cached_embedding_provenance(root, model_cfg, folds)
    else:
        adapter = load_adapter(model_cfg, device, expression_genes)
        model_expr_frame = expression_frame_for_model(expr_frame, model_cfg)
        if adapter.gene_order is None:
            raise ValueError(f"{name}: adapter did not resolve a gene order")
        save_gene_order(root / "manifest" / "model_gene_orders" / f"{name}.txt", adapter.gene_order)
        write_json(
            root / "manifest" / "model_provenance" / f"{name}.json",
            {
                "model": name,
                "family": model_cfg["family"],
                "checkpoint": model_cfg.get("checkpoint"),
                "manifest": model_cfg.get("manifest"),
                "model_py": model_cfg.get("model_py"),
                "gene_order_path": model_cfg.get("gene_order_path"),
                "gene_order_source": model_cfg.get("gene_order_source"),
                "expression_column_mapping": model_cfg.get("expression_column_mapping"),
                "input_preprocessing": {**cfg.get("preprocessing", {}), **model_cfg.get("input_preprocessing", {})},
                "downstream": down_cfg,
                "n_genes": len(adapter.gene_order),
            },
        )
    can_bilinear = model_cfg["family"] in set(cfg.get("bilinear_head", {}).get("enabled_model_families", []))
    can_dual_pca = model_cfg["family"] in set(cfg.get("dual_pca_logreg", {}).get("enabled_model_families", []))

    for _, task in task_panel.iterrows():
        task_id = task["task_id"]
        task_folds = folds[folds["task_id"].eq(task_id)]
        for fold in sorted(task_folds["fold"].unique()):
            fold_dir = root / "embeddings" / name / task_id / f"fold_{int(fold)}"
            test = task_folds[task_folds["fold"].eq(fold)].sort_values("patient_id")
            train = task_folds[~task_folds["fold"].eq(fold)].sort_values("patient_id")
            train_ids = train["patient_id"].tolist()
            test_ids = test["patient_id"].tolist()
            y_train = train["y"].to_numpy(dtype=np.int64)
            y_test = test["y"].to_numpy(dtype=np.int64)
            identity_gene_order = (
                load_cached_gene_order(model_cfg)
                if model_cfg["family"] in CACHED_EMBEDDING_FAMILIES
                else list(adapter.gene_order if adapter is not None else [])
            )
            expected_predictions: list[tuple[str, Path, Path, dict[str, Any]]] = []
            unsupported_heads: list[tuple[str, str]] = []
            if model_cfg["family"] in CACHED_EMBEDDING_FAMILIES:
                expected_predictions.append(
                    (
                        "native",
                        fold_dir / "native" / "test_predictions.csv",
                        fold_dir / "native" / "logreg" / "fit_meta.json",
                        artifact_identity(
                            cfg, model_cfg, "native", task, int(fold), train_ids, test_ids, y_train, y_test, identity_gene_order, down_cfg
                        ),
                    )
                )
                unsupported_heads = [
                    (head, "cached_bulk_embeddings_are_patient_level_not_gene_tokens")
                    for head in ["mean", "max", "pma_native", "trainable_attention", "bilinear", "dual_pca_logreg"]
                ]
            elif adapter is not None:
                native_head_for_resume = "pma_native" if adapter.supports_tokens else "native"
                expected_predictions.append(
                    (
                        native_head_for_resume,
                        fold_dir / native_head_for_resume / "test_predictions.csv",
                        fold_dir / native_head_for_resume / "logreg" / "fit_meta.json",
                        artifact_identity(
                            cfg,
                            model_cfg,
                            native_head_for_resume,
                            task,
                            int(fold),
                            train_ids,
                            test_ids,
                            y_train,
                            y_test,
                            identity_gene_order,
                            down_cfg,
                        ),
                    )
                )
                if adapter.supports_tokens:
                    for pooled_head in ["mean", "max"]:
                        expected_predictions.append(
                            (
                                pooled_head,
                                fold_dir / pooled_head / "test_predictions.csv",
                                fold_dir / pooled_head / "logreg" / "fit_meta.json",
                                artifact_identity(
                                    cfg,
                                    model_cfg,
                                    pooled_head,
                                    task,
                                    int(fold),
                                    train_ids,
                                    test_ids,
                                    y_train,
                                    y_test,
                                    identity_gene_order,
                                    down_cfg,
                                ),
                            )
                        )
                    expected_predictions.append(
                        (
                            "trainable_attention",
                            fold_dir / "trainable_attention" / "test_predictions.csv",
                            fold_dir / "trainable_attention" / "fit_meta.json",
                            artifact_identity(
                                cfg,
                                model_cfg,
                                "trainable_attention",
                                task,
                                int(fold),
                                train_ids,
                                test_ids,
                                y_train,
                                y_test,
                                identity_gene_order,
                                down_cfg,
                            ),
                        )
                    )
                    if can_bilinear:
                        bdir = root / "bilinear" / name / task_id / f"fold_{int(fold)}"
                        expected_predictions.append(
                            (
                                "bilinear",
                                bdir / "test_predictions.csv",
                                bdir / "fit_meta.json",
                                artifact_identity(
                                    cfg,
                                    model_cfg,
                                    "bilinear",
                                    task,
                                    int(fold),
                                    train_ids,
                                    test_ids,
                                    y_train,
                                    y_test,
                                    identity_gene_order,
                                    down_cfg,
                                ),
                            )
                        )
                    if can_dual_pca:
                        expected_predictions.append(
                            (
                                "dual_pca_logreg",
                                fold_dir / "dual_pca_logreg" / "test_predictions.csv",
                                fold_dir / "dual_pca_logreg" / "fit_meta.json",
                                artifact_identity(
                                    cfg,
                                    model_cfg,
                                    "dual_pca_logreg",
                                    task,
                                    int(fold),
                                    train_ids,
                                    test_ids,
                                    y_train,
                                    y_test,
                                    identity_gene_order,
                                    down_cfg,
                                ),
                            )
                        )
                else:
                    unsupported_heads = [
                        (head, "model_does_not_expose_token_embeddings")
                        for head in ["mean", "max", "pma_native", "trainable_attention", "bilinear", "dual_pca_logreg"]
                    ]

            completed_heads: set[str] = set()
            expected_identity_by_head = {head: identity for head, _, _, identity in expected_predictions}
            for head, pred_path, meta_path, expected_identity in expected_predictions:
                if prediction_complete(pred_path, test_ids, y_test, meta_path, expected_identity):
                    append_existing_prediction(
                        metrics=metrics,
                        preds=preds,
                        model=name,
                        head=head,
                        task=task,
                        fold=int(fold),
                        pred_path=pred_path,
                        fit_meta_path=meta_path,
                        expected_identity=expected_identity,
                    )
                    completed_heads.add(head)
            for head, reason in unsupported_heads:
                missing.append({"model": name, "head": head, "task_id": task_id, "fold": int(fold), "reason": reason})

            expected_heads = {head for head, _, _, _ in expected_predictions}
            missing_heads = expected_heads - completed_heads
            if expected_predictions and not missing_heads:
                write_metric_outputs(root, name, metrics, preds)
                log_status(root, stage="downstream", model=name, task_id=task_id, fold=int(fold), status="reused")
                continue

            fold_status = "complete"
            error_reason = None
            computed_heads: list[str] = []
            try:
                if model_cfg["family"] in CACHED_EMBEDDING_FAMILIES:
                    write_sample_ids(fold_dir / "train_sample_ids.txt", train_ids)
                    write_sample_ids(fold_dir / "test_sample_ids.txt", test_ids)
                    write_fold_labels(fold_dir / "labels.csv", train_ids, y_train, test_ids, y_test)
                    if "native" in missing_heads:
                        x_train = load_cached_features(model_cfg, str(task["cancer"]), train_ids)
                        x_test = load_cached_features(model_cfg, str(task["cancer"]), test_ids)
                        save_numpy(fold_dir / "train_native_embeddings.npy", x_train)
                        save_numpy(fold_dir / "test_native_embeddings.npy", x_test)
                        head_dir = fold_dir / "native"
                        prob, extra = eval_logreg_head(
                            x_train,
                            y_train,
                            x_test,
                            y_test,
                            cfg,
                            c_grid=down_cfg.get("logreg_c_grid"),
                            feature_standardize=bool(down_cfg.get("head_feature_standardize", False)),
                            outdir=head_dir / "logreg",
                            save_feature_matrices=bool(cfg["runtime"].get("save_head_feature_matrices", True)),
                        )
                        write_test_predictions(head_dir / "test_predictions.csv", test_ids, y_test, prob)
                        attach_artifact_identity(head_dir / "logreg" / "fit_meta.json", expected_identity_by_head.get("native"))
                        metrics.append(metric_row(name, "native", task, int(fold), y_test, prob, extra))
                        preds.extend(prediction_rows(name, "native", task, int(fold), test_ids, y_test, prob))
                        computed_heads.append("native")
                    write_metric_outputs(root, name, metrics, preds)
                    if missing:
                        outdir = root / "metrics" / name
                        outdir.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame(missing).to_csv(outdir / "missingness.csv", index=False)
                    if completed_heads and computed_heads:
                        fold_status = "partial_reused"
                    log_status(
                        root,
                        stage="downstream",
                        model=name,
                        task_id=task_id,
                        fold=int(fold),
                        status=fold_status,
                        reused_heads=sorted(completed_heads),
                        computed_heads=computed_heads,
                    )
                    continue

                assert adapter is not None
                write_sample_ids(fold_dir / "train_sample_ids.txt", train_ids)
                write_sample_ids(fold_dir / "test_sample_ids.txt", test_ids)
                write_fold_labels(fold_dir / "labels.csv", train_ids, y_train, test_ids, y_test)
                save_gene_order(fold_dir / "gene_order.txt", adapter.gene_order)
                x_train, x_test, _ = prepare_fold_expression(
                    cfg,
                    model_expr_frame,
                    train_ids,
                    test_ids,
                    adapter.gene_order,
                    preprocessing=model_cfg.get("input_preprocessing"),
                    scaler_outdir=fold_dir / "preprocessing",
                )

                native_head = "pma_native" if adapter.supports_tokens else "native"
                if native_head in missing_heads:
                    native = adapter.native_embeddings(x_train, cfg["runtime"]["batch_size_embed_gpu"])
                    native_test = adapter.native_embeddings(x_test, cfg["runtime"]["batch_size_embed_gpu"])
                    save_numpy(fold_dir / f"train_{native_head}_embeddings.npy", native)
                    save_numpy(fold_dir / f"test_{native_head}_embeddings.npy", native_test)

                    head_dir = fold_dir / native_head
                    prob, extra = eval_logreg_head(
                        native,
                        y_train,
                        native_test,
                        y_test,
                        cfg,
                        c_grid=down_cfg.get("logreg_c_grid"),
                        feature_standardize=bool(down_cfg.get("head_feature_standardize", False)),
                        outdir=head_dir / "logreg",
                        save_feature_matrices=bool(cfg["runtime"].get("save_head_feature_matrices", True)),
                    )
                    write_test_predictions(head_dir / "test_predictions.csv", test_ids, y_test, prob)
                    attach_artifact_identity(head_dir / "logreg" / "fit_meta.json", expected_identity_by_head.get(native_head))
                    metrics.append(metric_row(name, native_head, task, int(fold), y_test, prob, extra))
                    preds.extend(prediction_rows(name, native_head, task, int(fold), test_ids, y_test, prob))
                    computed_heads.append(native_head)

                token_heads = {"mean", "max", "trainable_attention", "bilinear", "dual_pca_logreg"}
                if adapter.supports_tokens and (missing_heads & token_heads):
                    bs = cfg["runtime"]["batch_size_embed_gpu"] if device == "cuda" else cfg["runtime"]["batch_size_embed_cpu"]
                    train_tokens = adapter.token_embeddings(x_train, int(bs), cfg["runtime"].get("token_dtype", "float16"))
                    test_tokens = adapter.token_embeddings(x_test, int(bs), cfg["runtime"].get("token_dtype", "float16"))
                    if cfg["runtime"].get("save_token_embeddings", True):
                        save_numpy(fold_dir / "train_token_embeddings.npy", train_tokens)
                        save_numpy(fold_dir / "test_token_embeddings.npy", test_tokens)

                    for head, (xf_train, xf_test) in {
                        "mean": (train_tokens.astype(np.float32).mean(axis=1), test_tokens.astype(np.float32).mean(axis=1)),
                        "max": (train_tokens.astype(np.float32).max(axis=1), test_tokens.astype(np.float32).max(axis=1)),
                    }.items():
                        if head not in missing_heads:
                            continue
                        save_numpy(fold_dir / f"train_{head}_embeddings.npy", xf_train)
                        save_numpy(fold_dir / f"test_{head}_embeddings.npy", xf_test)
                        head_dir = fold_dir / head
                        prob, extra = eval_logreg_head(
                            xf_train,
                            y_train,
                            xf_test,
                            y_test,
                            cfg,
                            c_grid=down_cfg.get("logreg_c_grid"),
                            feature_standardize=bool(down_cfg.get("head_feature_standardize", False)),
                            outdir=head_dir / "logreg",
                            save_feature_matrices=bool(cfg["runtime"].get("save_head_feature_matrices", True)),
                        )
                        write_test_predictions(head_dir / "test_predictions.csv", test_ids, y_test, prob)
                        attach_artifact_identity(head_dir / "logreg" / "fit_meta.json", expected_identity_by_head.get(head))
                        metrics.append(metric_row(name, head, task, int(fold), y_test, prob, extra))
                        preds.extend(prediction_rows(name, head, task, int(fold), test_ids, y_test, prob))
                        computed_heads.append(head)

                    if "trainable_attention" in missing_heads:
                        attn_dir = fold_dir / "trainable_attention"
                        prob, attn_meta = train_attention_head(
                            train_tokens,
                            y_train,
                            test_tokens,
                            y_test,
                            cfg,
                            attn_dir,
                            seed=int(cfg["seed"]) + int(fold),
                            train_ids=train_ids,
                            test_ids=test_ids,
                        )
                        write_test_predictions(attn_dir / "test_predictions.csv", test_ids, y_test, prob)
                        attach_artifact_identity(attn_dir / "fit_meta.json", expected_identity_by_head.get("trainable_attention"))
                        metrics.append(
                            metric_row(
                                name,
                                "trainable_attention",
                                task,
                                int(fold),
                                y_test,
                                prob,
                                {
                                    "inner_auc": attn_meta.get("mean_inner_val_auc"),
                                    "selected_final_epochs": attn_meta.get("selected_final_epochs"),
                                },
                            )
                        )
                        preds.extend(prediction_rows(name, "trainable_attention", task, int(fold), test_ids, y_test, prob))
                        computed_heads.append("trainable_attention")

                    if can_bilinear and "bilinear" in missing_heads:
                        bdir = root / "bilinear" / name / task_id / f"fold_{int(fold)}"
                        write_sample_ids(bdir / "train_sample_ids.txt", train_ids)
                        write_sample_ids(bdir / "test_sample_ids.txt", test_ids)
                        write_fold_labels(bdir / "labels.csv", train_ids, y_train, test_ids, y_test)
                        prob, best, inner_auc = train_bilinear(train_tokens, y_train, test_tokens, y_test, cfg, bdir)
                        write_test_predictions(bdir / "test_predictions.csv", test_ids, y_test, prob)
                        attach_artifact_identity(bdir / "fit_meta.json", expected_identity_by_head.get("bilinear"))
                        metrics.append(
                            metric_row(
                                name,
                                "bilinear",
                                task,
                                int(fold),
                                y_test,
                                prob,
                                {"best_rank": best["rank"], "best_lr": best["lr"], "inner_auc": inner_auc},
                            )
                        )
                        preds.extend(prediction_rows(name, "bilinear", task, int(fold), test_ids, y_test, prob))
                        computed_heads.append("bilinear")

                    if can_dual_pca and "dual_pca_logreg" in missing_heads:
                        pca_dir = fold_dir / "dual_pca_logreg"
                        prob, pca_meta = train_dual_pca_logreg(train_tokens, y_train, test_tokens, y_test, cfg, pca_dir)
                        write_test_predictions(pca_dir / "test_predictions.csv", test_ids, y_test, prob)
                        attach_artifact_identity(pca_dir / "fit_meta.json", expected_identity_by_head.get("dual_pca_logreg"))
                        metrics.append(
                            metric_row(
                                name,
                                "dual_pca_logreg",
                                task,
                                int(fold),
                                y_test,
                                prob,
                                {
                                    "best_n_components": pca_meta.get("best_n_components"),
                                    "best_c": pca_meta.get("best_c"),
                                    "inner_auc": pca_meta.get("inner_auc"),
                                },
                            )
                        )
                        preds.extend(prediction_rows(name, "dual_pca_logreg", task, int(fold), test_ids, y_test, prob))
                        computed_heads.append("dual_pca_logreg")

                    del train_tokens, test_tokens
                elif not adapter.supports_tokens:
                    pass
                if completed_heads and computed_heads:
                    fold_status = "partial_reused"
            except Exception as e:
                fold_status = "failed"
                error_reason = repr(e)
                missing.append({"model": name, "head": "all", "task_id": task_id, "fold": int(fold), "reason": repr(e)})
            write_metric_outputs(root, name, metrics, preds)
            if missing:
                outdir = root / "metrics" / name
                outdir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(missing).to_csv(outdir / "missingness.csv", index=False)
            status_payload = {
                "stage": "downstream",
                "model": name,
                "task_id": task_id,
                "fold": int(fold),
                "status": fold_status,
            }
            if error_reason is not None:
                status_payload["reason"] = error_reason
            if completed_heads:
                status_payload["reused_heads"] = sorted(completed_heads)
            if computed_heads:
                status_payload["computed_heads"] = computed_heads
            log_status(root, **status_payload)
            gc.collect()

    write_metric_outputs(root, name, metrics, preds)
    if missing:
        outdir = root / "metrics" / name
        outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(missing).to_csv(outdir / "missingness.csv", index=False)
    log_status(root, stage="downstream", model=name, status="done")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "run_config.json"))
    ap.add_argument("--smoke-tasks", type=int, default=None)
    ap.add_argument("--limit-models", type=int, default=None)
    ap.add_argument("--skip-raw", action="store_true")
    ap.add_argument("--only-raw", action="store_true")
    ap.add_argument("--model-names", nargs="+", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if not output_root(cfg).is_relative_to(Path(__file__).resolve().parents[1] / "reproduction"):
        raise SystemExit("Run baseline refits through scripts/reproduce_baseline.py in a separate reproduction directory")
    os.environ["FIG2_TORCH_THREADS"] = str(cfg["runtime"].get("torch_num_threads", 1))
    seed_everything(cfg["seed"], cfg["runtime"].get("deterministic_algorithms", True))
    ensure_output_dirs(cfg)
    root = output_root(cfg)
    write_json(root / "manifest" / "software_versions_downstream.json", collect_software_versions(include_torch=True))
    expression_genes = expression_gene_columns(cfg["expression_path"])
    expr_frame = load_expression_frame(cfg["expression_path"])
    task_panel = pd.read_csv(root / "tasks" / "task_panel_top100.csv")
    folds = pd.read_csv(root / "folds" / "fold_assignments.csv")
    if args.smoke_tasks:
        task_panel = task_panel.head(args.smoke_tasks).copy()
        folds = folds[folds["task_id"].isin(set(task_panel["task_id"]))].copy()

    if args.only_raw and args.skip_raw:
        raise SystemExit("--only-raw and --skip-raw cannot be combined")

    if not args.skip_raw:
        run_raw_baseline(cfg, task_panel, folds, expression_genes, expr_frame)
    if args.only_raw:
        return 0

    device = resolve_device(cfg)
    try:
        import torch

        print(
            "[DEVICE] "
            f"resolved_device={device} "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
            f"cuda_available={torch.cuda.is_available()} "
            f"cuda_count={torch.cuda.device_count()}",
            flush=True,
        )
    except Exception as e:
        print(f"[DEVICE] resolved_device={device} torch_status={e!r}", flush=True)
    models = cfg["models"][: args.limit_models] if args.limit_models else cfg["models"]
    if args.model_names:
        requested = list(args.model_names)
        requested_set = set(requested)
        models = [m for m in models if m["name"] in requested_set]
        found = {m["name"] for m in models}
        missing = sorted(requested_set - found)
        if missing:
            raise SystemExit(f"Unknown --model-names entries: {missing}")
        models = sorted(models, key=lambda m: requested.index(m["name"]))
    for model_cfg in models:
        run_model(cfg, model_cfg, task_panel, folds, expression_genes, expr_frame, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
