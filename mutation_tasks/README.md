# M1000 TCGA mutation benchmark

This workspace evaluates M1000 128D at **step 558,000, epoch 775**, the minimum of the recorded pretraining validation loss. The frozen Figure 2 panel contains 100 cancer–mutation tasks in 16 TCGA cohorts. All methods use the same five held-out patient folds. M1000 uses the checkpoint's frozen ARCHS4 normalization and gene order.

The benchmark includes M1000 PMA, mean and max pooling, trainable attention, bilinear, and dual PCA with logistic regression. The imported comparisons are raw-expression logistic regression and random forest, ARCHS4 autoencoder, BulkRNABERT, and BulkFormer. Preparation checks each copied fold's patient IDs, labels, predictions, AUROC, and trapezoidal AUPRC before launching M1000.

## Verify the paper tables

From the M1000 repository root, run `python -B mutation_tasks/paper.py verify`. This checks the published checksums, 100 frozen tasks across 16 cohorts, five folds per method, and the 1,100 means recomputed from all 5,500 fold metrics. The aggregate test reads the nonidentifying task panel and reports the total held-out support across methods.

For authorized evaluation with individual predictions, restore `outputs/results/all_predictions.csv` and `outputs/folds/fold_assignments.csv` from the exact benchmark release. Run `python -B mutation_tasks/paper.py verify --predictions` to validate all patient and fold assignments and replay AUROC and trapezoidal AUPRC from the 496,738 saved scores. The [asset inventory](../Datasets/asset_inventory.csv) identifies exact paths and hashes.

## Restore benchmark inputs

The Git release provides the scientific code, runtime contract, task panel and public aggregate readouts. Training requires the authenticated input inventory, expression, the locked TCGA folds, baseline representations, weights, annotations, and the reference Figure 2 evaluation artifacts. The frozen import manifest describes 27,667 files. Obtain the completed `mutation_tasks` input mirror through the study's data custodian with the applicable access permissions. The mirror can be mounted at any location. Preview its contents and then restore them locally:

```bash
python -B mutation_tasks/paper.py restore --mirror /path/to/authorized/mutation_tasks --dry-run
python -B mutation_tasks/paper.py restore --mirror /path/to/authorized/mutation_tasks
```

The installer validates the frozen inventory hash and every copied file, reuses matching local files, and installs the manifest after all inputs pass. Set `M1000_MUTATION_PYTHON` to the intended Python executable. After restoration, run the standard launcher without `--bootstrap`. The original-source bootstrap is also available to users with the upstream inputs.

## Run on Slurm

From the M1000 repository root, preview the job commands and submit the approved job graph.

```bash
python -B mutation_tasks/slurm/submit_pipeline.py --dry-run
python -B mutation_tasks/slurm/submit_pipeline.py --submit
```

Bootstrap reads the published Figure 2 artifacts, the packaged M1000 and baseline models, and the recorded TCGA source files. It stages regular files under this directory and records their source and SHA-256 in `outputs/manifest/import_manifest.json`. For `--bootstrap`, set `FOUNDATIONDX_MUTATION_FIGURE_INPUTS` to the original Figure 2 outputs directory, `FOUNDATIONDX_MUTATION_EXPRESSION` to the pinned pan-TCGA expression CSV, and `FOUNDATIONDX_MUTATION_RAW` to the directory containing `TCGA_driverMutations.csv` and the original `tcga_<cohort>` subdirectories. Set `FOUNDATIONDX_MUTATION_PRETRAINING` if the fully restored pretraining assets are outside the repository’s `Pretraining` directory. Bootstrap also copies the 16 per-cancer BulkRNABERT source TPM matrices recorded in the Figure 2 provenance. Allow about 100 GiB for the inputs, frozen representations, and fitted artifacts.

Once staging succeeds, use `--dry-run` and `--submit` without `--bootstrap` for a standalone run. Existing, matching outputs are validated and reused by the jobs. An incomplete M1000 head resumes from the last committed result. If a committed identity or checksum differs, the worker reports the path and fails. After diagnosis, `--extract-indices` and `--fit-indices` accept comma-separated indices for retried array elements. Extraction uses the lexicographically sorted cancer codes and fitting uses zero-based panel rank.

`state/submission.json` records the submitted job IDs and commands. Inspect the matching `.err` and `.out` files under `logs/slurm` for worker status and for messages marked `VALIDATED`, `FIT`, or `COMPLETE`. To recheck a finished package, preview and submit the CPU verification stage with `--verify-only`.

The workers use `python` from the active environment. Set `M1000_MUTATION_PYTHON` for another installation with the versions in `config/runtime_versions.json` and the PyTorch 2.6.0 CUDA 12.6 build. The original Figure 2 software record is under `provenance/figure2`.

## Reproduce a baseline independently

In an approved Slurm CPU allocation from this package directory, invoke the worker with the model key. This writes to `reproduction/<model>` and fits on the same locked panel using the packaged expression or cached features. Allocate 16 CPU cores for the random forest fit.

```bash
bash slurm/worker.sh reproduce --model raw_expression
```

The other keys are `autoencoder_archs4`, `bulkrnabert_tcga`, and `bulkformer_tcga`. The original extraction scripts and their checkpoint, gene-order, and mapping assets live under `assets/`. For a separate extraction experiment, use the upstream environments specified in those assets and supply local expression and output paths explicitly. BulkRNABERT uses `--raw-root inputs/bulkrnabert`. BulkFormer uses `--expression-path inputs/tcga/cleaned_TCGA33.csv`. The baseline refits consume the packaged, validated cache snapshots. Five BulkRNABERT CSV snapshots have different byte checksums from the source manifest, with matching float32 train and test representations on the locked folds required at preparation.

## Paper outputs

- `outputs/results/all_fold_metrics.csv` and `all_predictions.csv` provide 5,500 metrics and 496,738 held-out predictions.
- `outputs/results/all_summary_long.csv` has the 1,100 task-level means across five folds.
- `outputs/results/delta_vs_raw.csv` pairs each method with raw logistic regression for the same task. `paired_summary_vs_raw_lr.csv` summarizes the task deltas.
- `outputs/plots` holds editable PDF and SVG figures, PNG previews, and the plotted bin values.
- `outputs/results/methods.md` explains the selection, preprocessing, head tuning, and metric definitions.
- `outputs/manifest/release.json` records the verified run, counts, and final hashes.
