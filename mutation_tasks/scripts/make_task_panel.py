#!/usr/bin/env python3
"""Build deterministic TCGA driver-mutation task panel and shared folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import (
    collect_software_versions,
    copy_config_snapshot,
    ensure_output_dirs,
    file_sha256,
    load_config,
    load_driver_mutations,
    load_expression_metadata,
    make_outer_folds,
    make_task_id,
    output_root,
    seed_everything,
    write_json,
)


def build_panel(cfg: dict) -> None:
    seed_everything(cfg["seed"], cfg["runtime"].get("deterministic_algorithms", True))
    ensure_output_dirs(cfg)
    root = output_root(cfg)

    expr_meta = load_expression_metadata(cfg["expression_path"])
    mut = load_driver_mutations(cfg["mutation_path"])

    audit_rows = []
    eligible_rows = []

    for cancer, cancer_df in expr_meta.groupby("cancer_type", sort=True):
        expr_ids = sorted(cancer_df["patient_id"].unique().tolist())
        common_ids = sorted(set(expr_ids) & set(mut.index))
        n_expr = len(expr_ids)
        n_overlap = len(common_ids)
        audit_rows.append(
            {
                "cancer": cancer,
                "n_expression_patients": n_expr,
                "n_mutation_overlap": n_overlap,
                "passes_min_patients": int(n_overlap >= cfg["min_patients"]),
            }
        )
        if n_overlap < cfg["min_patients"]:
            continue

        sub = mut.loc[common_ids]
        pos_counts = sub.sum(axis=0).astype(int)
        for target, n_pos in pos_counts.items():
            n_pos = int(n_pos)
            n_total = int(n_overlap)
            n_neg = n_total - n_pos
            if n_pos >= cfg["min_positives"] and n_neg >= cfg["outer_k"]:
                eligible_rows.append(
                    {
                        "task_id": make_task_id(cancer, target),
                        "cancer": cancer,
                        "target": target,
                        "n_total": n_total,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "prevalence": n_pos / n_total,
                    }
                )

    eligible = pd.DataFrame(eligible_rows)
    if eligible.empty:
        raise SystemExit("No eligible cancer-target pairs found.")

    eligible = eligible.sort_values(
        ["n_pos", "prevalence", "cancer", "target"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    eligible["global_prevalence_rank"] = eligible.index + 1

    top = eligible.head(int(cfg["top_n_tasks"])).copy()
    if len(top) < int(cfg["top_n_tasks"]):
        raise SystemExit(f"Only {len(top)} eligible tasks found; requested {cfg['top_n_tasks']}")

    fold_rows = []
    for _, row in top.iterrows():
        cancer = row["cancer"]
        target = row["target"]
        task_id = row["task_id"]
        cancer_ids = sorted(expr_meta.loc[expr_meta["cancer_type"].eq(cancer), "patient_id"].unique().tolist())
        ids = sorted(set(cancer_ids) & set(mut.index))
        y = mut.loc[ids, target].astype(int).to_numpy()
        folds = make_outer_folds(y, int(cfg["outer_k"]), int(cfg["seed"]))
        for fold_idx, (_, test_idx) in enumerate(folds, start=1):
            for i in test_idx:
                fold_rows.append(
                    {
                        "task_id": task_id,
                        "cancer": cancer,
                        "target": target,
                        "patient_id": ids[int(i)],
                        "row_index": int(i),
                        "fold": fold_idx,
                        "y": int(y[int(i)]),
                    }
                )

    audit = pd.DataFrame(audit_rows).sort_values("cancer")
    folds = pd.DataFrame(fold_rows).sort_values(["task_id", "fold", "patient_id"]).reset_index(drop=True)

    (root / "tasks").mkdir(parents=True, exist_ok=True)
    (root / "folds").mkdir(parents=True, exist_ok=True)
    eligible.to_csv(root / "tasks" / "eligible_pairs_all.csv", index=False)
    top.to_csv(root / "tasks" / "task_panel_top100.csv", index=False)
    audit.to_csv(root / "tasks" / "sample_overlap_audit.csv", index=False)
    folds.to_csv(root / "folds" / "fold_assignments.csv", index=False)

    fold_cfg = {
        "seed": cfg["seed"],
        "outer_k": cfg["outer_k"],
        "fold_method": "StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=seed)",
        "task_panel": "global top N by n_pos after eligibility filtering",
    }
    write_json(root / "folds" / "fold_config.json", fold_cfg)
    copy_config_snapshot(cfg)

    manifest = {
        "expression_path": cfg["expression_path"],
        "expression_sha256": file_sha256(cfg["expression_path"]),
        "mutation_path": cfg["mutation_path"],
        "mutation_sha256": file_sha256(cfg["mutation_path"]),
        "n_expression_patients": int(len(expr_meta)),
        "n_mutation_patients": int(len(mut)),
        "n_eligible_pairs": int(len(eligible)),
        "n_selected_tasks": int(len(top)),
        "n_fold_rows": int(len(folds)),
    }
    write_json(root / "manifest" / "input_manifest.json", manifest)
    write_json(root / "manifest" / "software_versions_panel.json", collect_software_versions(include_torch=False))
    print(f"[OK] wrote task panel and folds under {root}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "run_config.json"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    build_panel(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
