# Reproduce the survival benchmark

For the paper’s time-dependent AUCs (TD-AUCs), start with the [figure tables](README.md#paper-td-aucs). This guide explains how to verify those tables, check the wider survival benchmark and rerun a study.

## Check the public results

Run the following commands from `survival_complete` in a GitHub checkout. Neither check requires patient-level data.

### Paper TD-AUCs

Use Python 3.11 or later to verify the figure inputs and reference PDFs for Figures 1B, 4A–B and Supplementary Figure 5. The script checks the file hashes and recalculates the plotted means from the fold or cohort scores. The standalone script ID for Supplementary Figure 5 is `supp4`.

```bash
python -B ../figure_scripts/paper.py verify-inputs 1b 4a 4b 4c 4d supp4
```

For Figure 4B, use the [Coxnet](../figure_scripts/plot_data/4b_cohorts.csv), [BulkRNABERT](../figure_scripts/plot_data/4c_cohorts.csv) and [BulkFormer](../figure_scripts/plot_data/4d_cohorts.csv) tables. Limit each to colon cancer, soft tissue sarcoma and melanoma. The `delta_none` and `delta_combat` columns give the uncorrected FoundationDX TD-AUC minus the comparator TD-AUC under the indicated correction. A positive value counts as a win for FoundationDX. Each cohort contributes equally to its cancer mean.

For [Supplementary Figure 5A](../figure_scripts/plot_data/2c_folds.csv), select rows with `status = ok` and average `auc` by cancer and model. The [cancer table](../figure_scripts/plot_data/2c_pairs.csv) records the number of eligible folds and each model's mean.

### Benchmark reports

Run the benchmark verifier with NumPy and pandas installed.

```bash
python -B workflow/benchmark.py verify --current
```

The verifier checks the five [benchmark reports](README.md#benchmark-reports) against the [release receipt](provenance/current_results.json). It recalculates equal-cohort means and checks metric keys, fitted-model coverage, and five-fold coverage for all 25 TCGA cancers. Every SKCM model covers 454 patients and 322 events.

The tables contain 1,349 metric rows and index 1,829 saved fits. The 344,439 prediction count adds the number of patients across all metric rows, so a patient can contribute to multiple models or evaluation arms.

The [historical evaluation script](workflow/runtime/scripts/evaluate.R) and [horizon function](workflow/runtime/scripts/figure_helpers.R) preserve the original benchmark calculations. For example, the historical cutoff of 36 months leaves no controls in GSE33113. The [paper calculation](../figure_scripts/scripts/survival_transfer.R) uses 35.9712525 months, with 17 cases and 49 controls. To reproduce historical TD-AUCs, calculate the horizon from the original follow-up times. Reading a rounded cutoff from `reports/metrics.csv` can change the treatment of ties, as in GSE40018.

## Check a hydrated installation

With authorized access, restore the tables, compressed prediction files, and SKCM specimen audit to the paths in the release receipt. Restore the fitted head and scoring directories recorded in the fit coverage table. Run the command from the GitHub checkout's `survival_complete` directory and pass the path to the restored package's `survival_complete` directory. [Release receipt](provenance/current_results.json) · [Fit coverage](reports/fit_coverage.csv)

```bash
python -B workflow/benchmark.py verify --current --full --data-root /path/to/authorized/package/survival_complete
```

The full check verifies the file hashes and compares held-out patients, folds, endpoints, and outcomes against the direct epoch-775 bilinear predictions. It also checks prediction and event counts for every metric row. The SKCM audit records 103 primary cases with 44 events and 351 metastatic cases with 278 events.

To reconstruct the receipt from restored tables and predictions, run `python -B workflow/benchmark.py export-receipt --data-root /path/to/authorized/package/survival_complete`. It prints the receipt as JSON.

### Recalculate the paper TD-AUCs

Follow the [figure environment instructions](../figure_scripts/README.md#set-up-the-figure-environment). The figure scripts read the restored `survival_complete` directory alongside `figure_scripts`. Use the v2 receipt and the [external cohort configuration](workflow/config/tcga_external.json) from this checkout.

- Figures 1B and 4A read TCGA predictions from `tcga/outputs/by_cancer/<cancer>/predictions.csv.gz` for COAD, SARC and SKCM.
- The external comparisons use `results/predictions.csv.gz` under `breast`, `colon`, `melanoma_oneModel` and `soft_tissue_sarcoma_oneModel`. Breast and colon store the ComBat predictions separately under `combat_transductive/results/`. The melanoma and sarcoma files include both arms.
- Supplementary Figure 5 uses `tcga/results/` and the original bilinear fit records listed in `tcga/results/fit_coverage.csv`.

From the restored `survival_complete` directory, rebuild the plotting tables in a separate directory and check them against the paper’s checksums.

```bash
python -B ../figure_scripts/paper.py prepare 1b 4a 4b 4c 4d supp4 --output ../rebuilt_inputs
python -B ../figure_scripts/paper.py verify-inputs 1b 4a 4b 4c 4d supp4 --output ../rebuilt_inputs
```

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
