#!/usr/bin/env python3
"""Collect per-model fold metrics, predictions, summaries, and missingness."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import collect_software_versions, ensure_output_dirs, load_config, output_root, safe_auprc, write_json


CACHED_EMBEDDING_FAMILIES = {"bulkrnabert_cached", "bulkformer_cached"}
METRIC_KEYS = ["model", "head", "task_id", "fold"]


def ensure_auprc_schema(fold_df: pd.DataFrame, pred_df: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Convert historical AP-labelled metric tables by recomputing AUPRC from predictions."""
    if "auprc" in fold_df.columns:
        return fold_df.drop(columns=["aupr"], errors="ignore")
    if "aupr" not in fold_df.columns:
        raise ValueError(f"{source} contains neither auprc nor the historical aupr/AP field")
    required = set(METRIC_KEYS + ["y", "probability"])
    missing = required - set(pred_df.columns)
    if missing:
        raise ValueError(f"Cannot migrate historical AP metrics in {source}; predictions are missing {sorted(missing)}")
    rows = []
    for key, group in pred_df.groupby(METRIC_KEYS, sort=False):
        rows.append(
            {
                **dict(zip(METRIC_KEYS, key)),
                "auprc": safe_auprc(
                    group["y"].to_numpy(dtype=np.int64),
                    group["probability"].to_numpy(dtype=float),
                ),
            }
        )
    derived = pd.DataFrame(rows)
    out = fold_df.drop(columns=["aupr"]).merge(
        derived,
        on=METRIC_KEYS,
        how="left",
        validate="one_to_one",
        indicator="_auprc_merge",
    )
    if not out["_auprc_merge"].eq("both").all():
        raise ValueError(f"Cannot derive AUPRC for every historical metric row in {source}")
    return out.drop(columns=["_auprc_merge"])


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()
    summary = (
        fold_df.groupby(["model", "head", "task_id", "cancer", "target"], as_index=False)
        .agg(
            mean_auc=("auc", "mean"),
            std_auc=("auc", "std"),
            mean_auprc=("auprc", "mean"),
            std_auprc=("auprc", "std"),
            n_folds=("fold", "nunique"),
            n_test_total=("n_test", "sum"),
            n_pos_test_total=("n_pos_test", "sum"),
            n_neg_test_total=("n_neg_test", "sum"),
        )
        .sort_values(["model", "head", "cancer", "target"])
    )
    return summary


def expected_metric_index(cfg: dict, task_panel: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    task_folds = folds[["task_id", "fold"]].drop_duplicates()
    raw_heads = ["logreg"]
    if bool(cfg.get("raw_baseline", {}).get("random_forest", {}).get("enabled", False)):
        raw_heads.append("random_forest")
    for head in raw_heads:
        for row in task_folds.itertuples(index=False):
            rows.append({"model": "raw_expression", "head": head, "task_id": row.task_id, "fold": int(row.fold)})

    bilinear_families = set(cfg.get("bilinear_head", {}).get("enabled_model_families", []))
    dual_pca_families = set(cfg.get("dual_pca_logreg", {}).get("enabled_model_families", []))
    for model_cfg in cfg.get("models", []):
        name = model_cfg["name"]
        family = model_cfg["family"]
        if family in CACHED_EMBEDDING_FAMILIES:
            heads = ["native"]
        elif bool(model_cfg.get("supports_tokens", False)):
            heads = ["pma_native", "mean", "max", "trainable_attention"]
            if family in bilinear_families:
                heads.append("bilinear")
            if family in dual_pca_families:
                heads.append("dual_pca_logreg")
        else:
            heads = ["native"]
        for head in heads:
            for row in task_folds.itertuples(index=False):
                rows.append({"model": name, "head": head, "task_id": row.task_id, "fold": int(row.fold)})
    expected = pd.DataFrame(rows)
    if expected.empty:
        return expected
    task_meta = task_panel[["task_id", "cancer", "target"]].drop_duplicates()
    return expected.merge(task_meta, on="task_id", how="left")


def find_missing_expected_metrics(cfg: dict, root: Path, all_metrics: pd.DataFrame) -> pd.DataFrame:
    task_panel_path = root / "tasks" / "task_panel_top100.csv"
    folds_path = root / "folds" / "fold_assignments.csv"
    if not task_panel_path.exists() or not folds_path.exists():
        return pd.DataFrame()
    task_panel = pd.read_csv(task_panel_path)
    folds = pd.read_csv(folds_path)
    expected = expected_metric_index(cfg, task_panel, folds)
    if expected.empty:
        return expected
    if all_metrics.empty:
        return expected
    observed_cols = ["model", "head", "task_id", "fold"]
    observed = all_metrics[observed_cols].drop_duplicates()
    missing = expected.merge(observed, on=observed_cols, how="left", indicator=True)
    missing = missing[missing["_merge"].eq("left_only")].drop(columns="_merge")
    return missing.sort_values(["model", "head", "task_id", "fold"]).reset_index(drop=True)


def collect(cfg: dict, *, allow_incomplete: bool = False) -> int:
    ensure_output_dirs(cfg)
    root = output_root(cfg)

    metric_frames = []
    pred_frames = []
    missing_frames = []
    active_models = {"raw_expression"} | {str(model_cfg["name"]) for model_cfg in cfg.get("models", [])}
    for model_dir in sorted((root / "metrics").glob("*")):
        if not model_dir.is_dir():
            continue
        if model_dir.name not in active_models:
            continue
        fold_path = model_dir / "fold_metrics.csv"
        pred_path = model_dir / "predictions.csv"
        miss_path = model_dir / "missingness.csv"
        pred_df = pd.read_csv(pred_path, float_precision="round_trip") if pred_path.exists() and pred_path.stat().st_size else pd.DataFrame()
        if fold_path.exists() and fold_path.stat().st_size:
            fold_df = pd.read_csv(fold_path, float_precision="round_trip")
            metric_frames.append(ensure_auprc_schema(fold_df, pred_df, fold_path))
        if not pred_df.empty:
            pred_frames.append(pred_df)
        if miss_path.exists() and miss_path.stat().st_size:
            missing_frames.append(pd.read_csv(miss_path))

    all_metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    all_predictions = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    all_missing = pd.concat(missing_frames, ignore_index=True) if missing_frames else pd.DataFrame()
    summary = summarize(all_metrics)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(results_dir / "all_fold_metrics.csv", index=False)
    all_predictions.to_csv(results_dir / "all_predictions.csv", index=False)
    summary.to_csv(results_dir / "all_summary_long.csv", index=False)
    all_missing.to_csv(results_dir / "model_task_missingness.csv", index=False)

    if not summary.empty:
        wide_auprc = summary.pivot_table(
            index=["task_id", "cancer", "target"],
            columns=["model", "head"],
            values="mean_auprc",
            aggfunc="first",
        )
        wide_auc = summary.pivot_table(
            index=["task_id", "cancer", "target"],
            columns=["model", "head"],
            values="mean_auc",
            aggfunc="first",
        )
        wide_auprc.columns = [f"{m}__{h}" for m, h in wide_auprc.columns]
        wide_auc.columns = [f"{m}__{h}" for m, h in wide_auc.columns]
        wide_auprc.reset_index().to_csv(results_dir / "all_summary_wide_auprc.csv", index=False)
        wide_auc.reset_index().to_csv(results_dir / "all_summary_wide_auc.csv", index=False)

        raw = summary[summary["model"].eq("raw_expression") & summary["head"].eq("logreg")][
            ["task_id", "mean_auc", "mean_auprc"]
        ].rename(columns={"mean_auc": "raw_mean_auc", "mean_auprc": "raw_mean_auprc"})
        delta = summary.merge(raw, on="task_id", how="left")
        delta["delta_auc_vs_raw"] = delta["mean_auc"] - delta["raw_mean_auc"]
        delta["delta_auprc_vs_raw"] = delta["mean_auprc"] - delta["raw_mean_auprc"]
        delta.to_csv(results_dir / "delta_vs_raw.csv", index=False)

    missing_expected = find_missing_expected_metrics(cfg, root, all_metrics)
    missing_expected.to_csv(results_dir / "missing_expected_metrics.csv", index=False)

    write_json(
        root / "manifest" / "collection_manifest.json",
        {
            "n_fold_metric_rows": int(len(all_metrics)),
            "n_prediction_rows": int(len(all_predictions)),
            "n_summary_rows": int(len(summary)),
            "n_missing_rows": int(len(all_missing)),
            "n_missing_expected_metric_rows": int(len(missing_expected)),
            "allow_incomplete": allow_incomplete,
            "precision_recall_metric": {
                "name": "auprc",
                "integration": "trapezoidal",
                "implementation": "sklearn.metrics.auc(recall, precision)",
            },
            "software_versions": collect_software_versions(include_torch=False),
        },
    )
    if not missing_expected.empty and not allow_incomplete:
        print(f"[FAIL] missing {len(missing_expected)} expected metric rows; see {results_dir / 'missing_expected_metrics.csv'}")
        return 1
    print(f"[OK] collected results under {results_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config/run_config.json"))
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    return collect(load_config(args.config), allow_incomplete=args.allow_incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
