# Survival benchmark for the paper

The release consists of seven views. The TCGA view includes 25 in-domain PFS cancer tasks. Breast, colon, melanoma and soft tissue sarcoma have TCGA-to-external evaluations, and melanoma and sarcoma also have leave-one-dataset-out evaluations. Fixed scikit-survival Coxnet is the active raw-expression comparator. Random projection appears in the six external and leave-one-dataset-out views. The [current receipt](provenance/current_results.json) binds the tables and original published outputs to their checksums.

## Check the public results

From the `survival_complete` directory:

```bash
python -B workflow/benchmark.py verify --current
```

This checks all five public CSV files against the frozen publication receipt, recomputes all equal-cohort means, checks the unique metric keys and fitted-model coverage, and confirms that every SKCM model has 454 patients and 322 events. The 1,349 metric cells have total reported prediction support of 344,439. The fit index describes 1,829 saved fits. Public verification reads the aggregate tables.

## Check a hydrated installation

Restore the CSV and compressed prediction files at the paths in the [receipt](provenance/current_results.json), the fitted head and scoring directories recorded in [fit coverage](reports/fit_coverage.csv), and the SKCM specimen audit identified by the receipt. An authorized complete installation can be verified in place. From the public checkout, pass the path to its `survival_complete` directory.

```bash
python -B workflow/benchmark.py verify --current --full --data-root /path/to/authorized/package/survival_complete
```

This checks current artifact and head hashes, checks held-out patient identity, fold, endpoint and outcome against the direct epoch‑775 reference, and reconciles prediction and event counts for every metric cell. The producing SKCM specimen audit records 103 primary cases (44 events) and 351 metastatic cases (278 events). To independently reconstruct the release receipt from hydrated files, run `python -B workflow/benchmark.py export-receipt --data-root /path/to/authorized/package/survival_complete`. It prints JSON to standard output.

## Preview or rerun a study

The clean clone can preview the Slurm commands from the released aggregate schedules. With the original protected job roster present, the same command derives the graph directly from the training design. For example:

```bash
python -B workflow/benchmark.py train --run-id paper-coxnet --design fixed-coxnet --dry-run
python -B workflow/benchmark.py train --run-id paper-projection --design random-projection --dry-run
```

The other design names are `benchmark`, `tcga-external`, and `tcga-skcm-expanded`. The original base, transfer and expanded-SKCM graphs contain historical raw-model fits. Their output is interpreted under the active model selection recorded in the current release. The fixed-Coxnet and random-projection workflows consume authenticated prepared matrices, ComBat panels and completed reference fit receipts.

Restore the authorized cohort inputs, protected job/fold and input manifests, original reference fit directories and run provenance before submitting a fresh graph. The public [asset inventory](../Datasets/asset_inventory.csv) identifies the manifests, input roots and SHA-256 digests. For the historical SKCM preparation only, restore the original 103-primary-case reference labels specified by the frozen input inventory. They serve to check that matched original cases retained their outcomes. The public paper tables use the 454-patient release. The original 25-cancer data use the relative sibling directory structure specified by `workflow/config/run.json`. The expanded SKCM source can be supplied within M1000 using the filenames documented in [Datasets](../Datasets/README.md). Historical fold and split files must match the study release.

For fresh runs outside the source cluster, set `M1000_SURVIVAL_PYTHON`, `M1000_SURVIVAL_RSCRIPT`, `M1000_SURVIVAL_JAX_PYTHON`, and `M1000_SURVIVAL_BULKFORMER_PYTHON` as applicable to absolute executable paths. The selected interpreters become part of the new run seal. Review the resource requests and site partition names before using `--submit`. Use a new run ID for a fresh fit. A sealed run resumes with `--resume`.
