# Reproduce the survival benchmark

Use this guide to check the published summary tables, verify saved patient-level predictions and fitted heads, or rerun a study. The benchmark overview lists the evaluation designs and result tables. [Benchmark overview](README.md) · [SHA-256 receipt](provenance/current_results.json)

## Check the public results

From the `survival_complete` directory of a GitHub checkout, run this command in a Python environment with NumPy and pandas.

```bash
python -B workflow/benchmark.py verify --current
```

The verifier checks the five public CSV files against the release receipt. It recalculates equal-cohort means and checks metric keys, fitted-model coverage, and five-fold coverage for all 25 TCGA cancers. Every SKCM model covers 454 patients and 322 events.

The tables contain 1,349 metric rows and index 1,829 saved fits. The 344,439 prediction count adds the number of patients across all metric rows, so a patient can contribute to multiple models or evaluation arms.

## Check a hydrated installation

With authorized access, restore the tables, compressed prediction files, and SKCM specimen audit to the paths in the release receipt. Restore the fitted head and scoring directories recorded in the fit coverage table. Run the command from the GitHub checkout's `survival_complete` directory and pass the path to the restored package's `survival_complete` directory. [Release receipt](provenance/current_results.json) · [Fit coverage](reports/fit_coverage.csv)

```bash
python -B workflow/benchmark.py verify --current --full --data-root /path/to/authorized/package/survival_complete
```

The full check verifies the file hashes and compares held-out patients, folds, endpoints, and outcomes against the direct epoch-775 bilinear predictions. It also checks prediction and event counts for every metric row. The SKCM audit records 103 primary cases with 44 events and 351 metastatic cases with 278 events.

To reconstruct the receipt from restored tables and predictions, run `python -B workflow/benchmark.py export-receipt --data-root /path/to/authorized/package/survival_complete`. It prints the receipt as JSON.

## Preview or rerun a study

Run these commands from `survival_complete` to preview the Slurm jobs. A GitHub checkout uses the released schedules. With the original protected job roster in place, the launcher builds the jobs from the study design.

```bash
python -B workflow/benchmark.py train --run-id paper-coxnet --design fixed-coxnet --dry-run
python -B workflow/benchmark.py train --run-id paper-projection --design random-projection --dry-run
```

Use `benchmark` for the base benchmark, `tcga-external` for the TCGA-to-external evaluations, and `tcga-skcm-expanded` for the expanded SKCM evaluation. These designs replay the original training schedules, including their raw-expression fits. The published raw-expression baseline comes from the fixed-Coxnet design. Fixed Coxnet and random projection use the prepared matrices, ComBat panels, and reference fit receipts from the original runs.

Before submitting, restore the authorized cohort inputs, job and fold manifests, original reference fit directories, and run provenance. Use the original fold and split assignments for an exact replay. The 25-cancer benchmark expects the sibling data directories in the run configuration. Expanded SKCM preparation also needs the original primary-case reference labels to check that matched cases retained their outcomes. [Dataset guide](../Datasets/README.md) · [Asset inventory](../Datasets/asset_inventory.csv) · [Run configuration](workflow/config/run.json)

On another cluster, set the relevant interpreter variables to absolute executable paths. The workflow records them in the run seal.

- `M1000_SURVIVAL_PYTHON`
- `M1000_SURVIVAL_RSCRIPT`
- `M1000_SURVIVAL_JAX_PYTHON`
- `M1000_SURVIVAL_BULKFORMER_PYTHON`

Check the Slurm partitions and resource requests in the preview before using `--submit`. Use a new run ID for a fresh fit or `--resume` for an existing sealed run.
