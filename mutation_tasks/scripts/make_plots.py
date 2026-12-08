#!/usr/bin/env python3
"""Generate Figure 2 plots from collected summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import ensure_output_dirs, load_config, output_root


MODEL_LABELS = {
    "autoencoder_archs4": "AE ARCHS4",
    "bulkrnabert_tcga": "BulkRNABERT",
    "bulkformer_tcga": "BulkFormer",
    "m1000_128d_best_validation_step558000": "M1000 128D (epoch 775)",
    "raw_expression": "Raw expression",
}

HEAD_LABELS = {
    "logreg": "LR",
    "random_forest": "RF",
    "native": "native",
    "pma_native": "PMA",
    "mean": "mean",
    "max": "max",
    "trainable_attention": "attention",
    "bilinear": "bilinear",
    "dual_pca_logreg": "dual PCA LR",
}

FIG2_POOLING_HEADS = {"native", "pma_native", "mean", "max", "trainable_attention"}
AUXILIARY_HEADS = {"random_forest", "bilinear", "dual_pca_logreg"}


def binned_delta_rows(df: pd.DataFrame, n_bins: int = 6) -> pd.DataFrame:
    rows = []
    for model, subm0 in df.groupby("model", sort=True):
        n_unique = subm0["raw_mean_auprc"].nunique()
        if n_unique < 2:
            continue
        q = min(n_bins, n_unique)
        subm = subm0.copy()
        subm["raw_bin"] = pd.qcut(subm["raw_mean_auprc"], q=q, duplicates="drop")
        for (head, raw_bin), sub in subm.groupby(["head", "raw_bin"], observed=True):
            rows.append(
                {
                    "model": model,
                    "head": head,
                    "raw_bin": str(raw_bin),
                    "x_mean": sub["raw_mean_auprc"].mean(),
                    "delta_mean": sub["delta_auprc_vs_raw"].mean(),
                    "delta_std": sub["delta_auprc_vs_raw"].std(),
                    "n": len(sub),
                }
            )
    return pd.DataFrame(rows)


def save_figure(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=320)


def write_combined_figure2_plot(df: pd.DataFrame, plots: Path, plt, stem: str) -> None:
    binned = binned_delta_rows(df)
    binned.to_csv(plots / f"{stem}_binned_delta_auprc.csv", index=False)
    if binned.empty:
        return

    model_order = [m for m in MODEL_LABELS if m in set(binned["model"])]
    extra_models = sorted(set(binned["model"]) - set(model_order))
    model_order.extend(extra_models)
    n_models = len(model_order)
    n_cols = 3
    n_rows = int(np.ceil(n_models / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.8 * n_rows), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(-1)

    for ax, model in zip(axes, model_order):
        subm = binned[binned["model"].eq(model)]
        for head, sub in subm.groupby("head", sort=True):
            ax.errorbar(
                sub["x_mean"],
                sub["delta_mean"],
                yerr=sub["delta_std"].fillna(0),
                marker="o",
                linewidth=1.4,
                capsize=3,
                label=HEAD_LABELS.get(head, head),
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=11)
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.legend(frameon=False, fontsize=7)

    for ax in axes[n_models:]:
        ax.axis("off")
    for ax in axes[-n_cols:]:
        ax.set_xlabel("Raw expression LR mean AUPRC (trapezoidal)")
    for ax in axes[::n_cols]:
        ax.set_ylabel("Mean delta AUPRC (trapezoidal)")
    fig.tight_layout()
    save_figure(fig, plots / f"{stem}_delta_auprc_grid")
    plt.close(fig)


def plot(cfg: dict) -> None:
    ensure_output_dirs(cfg)
    root = output_root(cfg)

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.hashsalt": "m1000-mutation", "svg.fonttype": "none", "pdf.fonttype": 42})
    import matplotlib.pyplot as plt

    delta_path = root / "results" / "delta_vs_raw.csv"
    if not delta_path.exists():
        raise SystemExit(f"Missing {delta_path}; run 05_collect_results.py first")
    df = pd.read_csv(delta_path)
    df = df[~(df["model"].eq("raw_expression") & df["head"].eq("logreg"))].copy()
    df = df.dropna(subset=["raw_mean_auprc", "delta_auprc_vs_raw"])
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    pooling_df = df[df["head"].isin(FIG2_POOLING_HEADS) & ~df["model"].eq("raw_expression")].copy()
    auxiliary_df = df[df["head"].isin(AUXILIARY_HEADS)].copy()
    write_combined_figure2_plot(pooling_df, plots, plt, "figure2_pooling")
    write_combined_figure2_plot(auxiliary_df, plots, plt, "figure2_aux_rf_bilinear")
    write_combined_figure2_plot(df, plots, plt, "figure2_complete_all_heads")

    for model, subm in df.groupby("model", sort=True):
        fig, ax = plt.subplots(figsize=(8, 6))
        for head, sub in subm.groupby("head", sort=True):
            ax.scatter(sub["raw_mean_auprc"], sub["delta_auprc_vs_raw"], s=18, alpha=0.7, label=head)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Raw expression LR mean AUPRC (trapezoidal)")
        ax.set_ylabel("Delta mean AUPRC (trapezoidal) vs raw LR")
        ax.set_title(MODEL_LABELS.get(model, model))
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        save_figure(fig, plots / f"{model}_delta_auprc_scatter")
        plt.close(fig)

        binned = binned_delta_rows(subm)
        binned.to_csv(plots / f"{model}_binned_delta_auprc.csv", index=False)
        if not binned.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            for head, sub in binned.groupby("head", sort=True):
                ax.errorbar(
                    sub["x_mean"],
                    sub["delta_mean"],
                    yerr=sub["delta_std"].fillna(0),
                    marker="o",
                    capsize=4,
                    label=head,
                )
            ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.set_xlabel("Mean raw expression LR AUPRC (trapezoidal)")
            ax.set_ylabel("Mean delta AUPRC (trapezoidal) vs raw LR")
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            save_figure(fig, plots / f"{model}_binned_delta_auprc")
            plt.close(fig)

    print(f"[OK] wrote plots under {plots}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config/run_config.json"))
    plot(load_config(parser.parse_args().config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
