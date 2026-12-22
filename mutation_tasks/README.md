# FoundationDX TCGA mutation benchmark

We evaluated the frozen 128-dimensional M1000 encoder at pretraining step 558,000 (epoch 775) on 100 cancer–driver mutation tasks in 16 TCGA cohorts. For each task, all 11 methods share the same five held-out patient folds. The benchmark includes six FoundationDX heads and five comparisons. [Methods and metric definitions](outputs/results/methods.md)

## Verify the paper tables

From the repository root, use a Python 3.11 environment with the CPU verification dependencies.

```bash
python -m pip install numpy==2.3.5 pandas==2.3.3 scipy==1.16.3 scikit-learn==1.8.0
python -B mutation_tasks/paper.py verify
```

This checks the frozen task panel and published checksums, then recomputes 1,100 task-level means from 5,500 fold metric rows. The reported prediction support counts held-out scores across all methods and tasks.

### Files in Git

- [Task panel](outputs/tasks/task_panel_top100.csv) and [fold metrics](outputs/results/all_fold_metrics.csv)
- [Task-level means](outputs/results/all_summary_long.csv), [paired differences from raw logistic regression](outputs/results/delta_vs_raw.csv), and [summary of paired differences](outputs/results/paired_summary_vs_raw_lr.csv)
- [Methods](outputs/results/methods.md) and [release receipt](outputs/manifest/release.json)

Git contains aggregate results. The participant identifiers, binary labels, and fold assignments described in the original methods are in the authorized benchmark inputs and prediction export. [Verify individual predictions](#verify-individual-predictions)

The mutation benchmark appears in [Figure 2A](../figure_scripts/figures/2a.pdf), [2B](../figure_scripts/figures/2b.pdf), [2D](../figure_scripts/figures/2d.pdf) and [Supplementary Figure 4](../figure_scripts/supp_combined/Supplementary%20Figure%204%20-%20mutation%20benchmark.pdf). Collecting a completed run generates additional plots and bin values in `mutation_tasks/outputs/plots/`.

### Verify individual predictions

Obtain `mutation_tasks/outputs/results/all_predictions.csv` from the authorized results mirror and the matching `mutation_tasks/outputs/folds/fold_assignments.csv` from the authorized benchmark inputs. The input restore command below installs the fold assignments. Request the saved prediction export separately. [File inventory and checksums](../Datasets/asset_inventory.csv)

```bash
python -B mutation_tasks/paper.py verify --predictions
```

This checks patient membership and labels against the frozen folds and recalculates AUROC and trapezoidal area under the precision–recall curve (AUPRC) from the 496,738 saved scores.

## Restore benchmark inputs

For a rerun, obtain the sealed `mutation_tasks` input mirror from the study data custodian. Its manifest covers 27,667 files, including expression, the locked folds, baseline features and weights, annotations, and the original evaluation artifacts. From the repository root, preview the file count and copy size, then restore the inputs.

```bash
python -B mutation_tasks/paper.py restore --mirror /path/to/authorized/mutation_tasks --dry-run
python -B mutation_tasks/paper.py restore --mirror /path/to/authorized/mutation_tasks
```

The installer verifies the manifest and copied files, reuses matching local files, and installs the manifest after the files pass. The sealed inputs occupy about 40 GiB. Allow about 100 GiB for the inputs, cached representations, and fitted outputs.

## Run on Slurm

The training pipeline checks the exact package versions in the [runtime record](config/runtime_versions.json), including PyTorch 2.6.0 with CUDA 12.6. The worker uses `python` from the active environment. To select a different installation, export `M1000_MUTATION_PYTHON` with the path to its Python executable before submitting.

The launcher uses partitions named `cpu` and `gpu` and requests one `gpu:2g.20gb:1` resource per GPU job. Check these settings in the [launcher](slurm/submit_pipeline.py) for your cluster. After restoring the input mirror, run the dry run from the repository root to inspect the job graph, then submit it.

```bash
python -B mutation_tasks/slurm/submit_pipeline.py --dry-run
python -B mutation_tasks/slurm/submit_pipeline.py --submit
```

Preparation checks the published baseline predictions, labels and scores against the frozen folds. The pipeline then runs a GPU smoke test, extracts features, fits the FoundationDX heads, and collects the results. Matching artifacts are reused. The workers stop and report any identity or checksum mismatch.

Find job IDs in `mutation_tasks/state/submission.json` and logs in `mutation_tasks/logs/slurm/`. To retry selected elements, use `--extract-indices` or `--fit-indices` with comma-separated indices. Extraction indices follow sorted cancer codes. Fit indices use zero-based task-panel order. Add `--verify-only` to preview or run the CPU check of a completed package.

## Reproduce a baseline independently

After restoring the inputs, run this from the repository root in a Slurm CPU allocation with 16 cores for random forest.

```bash
cd mutation_tasks
bash slurm/worker.sh reproduce --model raw_expression
```

Other model keys are `autoencoder_archs4`, `bulkrnabert_tcga`, and `bulkformer_tcga`. Each refit uses the frozen folds and writes to `reproduction/<model>/`. The restored `assets/` directory holds each baseline’s extraction code and configuration. Separate embedding extraction uses the corresponding upstream environment and explicit local input and output paths. BulkRNABERT accepts `--raw-root inputs/bulkrnabert`, and BulkFormer accepts `--expression-path inputs/tcga/cleaned_TCGA33.csv`.

The refits use the packaged cache snapshots. Five BulkRNABERT CSVs differ in file bytes from their original manifest entries. Preparation checks that these copies contain the same float32 representations on the locked training and test folds.

## Bootstrap from the original sources

The authorized input mirror is the standard rerun route. For users with the original Figure 2 inputs, the one-time bootstrap reconstructs the staged package. Set these paths before running the launcher.

| Environment variable | Source |
|---|---|
| `FOUNDATIONDX_MUTATION_FIGURE_INPUTS` | Original Figure 2 outputs directory |
| `FOUNDATIONDX_MUTATION_EXPRESSION` | Pinned pan-TCGA expression CSV |
| `FOUNDATIONDX_MUTATION_RAW` | Directory with `TCGA_driverMutations.csv` and the original `tcga_<cohort>` directories |
| `FOUNDATIONDX_MUTATION_PRETRAINING` | Fully restored pretraining assets, if located outside the repository’s `Pretraining/` directory |

Preview with `python -B mutation_tasks/slurm/submit_pipeline.py --dry-run --bootstrap`. To stage inputs and run the benchmark, use `--submit --bootstrap` in the same environment. Bootstrap copies the 16 per-cancer BulkRNABERT TPM matrices and records imported file identities in `outputs/manifest/import_manifest.json`. The imported Figure 2 software record is under `provenance/figure2/`.
