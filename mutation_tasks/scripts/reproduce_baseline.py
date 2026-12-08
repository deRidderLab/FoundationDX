"""Independently refit one Figure 2 baseline from the staged inputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

from common import (
    collect_software_versions,
    ensure_output_dirs,
    expression_gene_columns,
    load_expression_frame,
    seed_everything,
    write_json,
)
from downstream import run_model, run_raw_baseline
from protocol import BASELINES, OUTPUTS, ROOT, config, exclusive, panel_and_folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(BASELINES), required=True)
    args = parser.parse_args()
    if "SLURM_JOB_ID" not in os.environ:
        raise SystemExit("Run this baseline refit on a Slurm compute node")
    cfg = config()
    panel, folds = panel_and_folds()
    destination = ROOT / "reproduction" / args.model
    cfg["output_root"] = str(destination)
    with exclusive(f"reproduce_{args.model}"):
        ensure_output_dirs(cfg)
        for relative in ("tasks/task_panel_top100.csv", "folds/fold_assignments.csv"):
            shutil.copyfile(OUTPUTS / relative, destination / relative)
        write_json(
            destination / "manifest/software_versions.json",
            collect_software_versions(include_torch=True),
        )
        seed_everything(cfg["seed"], cfg["runtime"]["deterministic_algorithms"])
        expression_path = Path(cfg["expression_path"])
        genes = expression_gene_columns(expression_path)
        expression = load_expression_frame(expression_path) if args.model in {"raw_expression", "autoencoder_archs4"} else None
        if args.model == "raw_expression":
            run_raw_baseline(cfg, panel, folds, genes, expression)
        else:
            model = next(row for row in cfg["models"] if row["name"] == args.model)
            run_model(cfg, model, panel, folds, genes, expression, device="cpu")


if __name__ == "__main__":
    main()
