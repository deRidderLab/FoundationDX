# Benchmark data

The public [asset inventory](asset_inventory.csv) records the expected relative path, source, access route, size and SHA-256 for the benchmark tables, cohort matrices, reference files and authorized input manifests. It covers both survival and mutation. Per-specimen source filenames, clinical records and fold assignments live in the authorized input mirrors. A hydrated installation can reproduce this inventory with `python -B Datasets/build_asset_inventory.py --data-root /path/to/authorized/repository` from the M1000 root.

## External and leave-one-dataset-out survival

The selected clinical tables, frozen expression panels and original study-level source provenance live under `melanoma/`, `soft_tissue_sarcoma/`, `breast/` and `colon/` in an authorized installation. The executable cohort inventory gives clinical paths, source types, grouping, and eligibility. Study accession identifiers appear there when applicable. [Cohort inventory](../survival_complete/workflow/config/datasets.json)

Restore the study-specific `m1000` and `native` matrices together with their ordered samples, genes, and preprocessing records. The staged GSE21050 and GSE30929 cohorts each have both panels. The colon release excludes GSE17537 (six events). The GSE40018/GSE40021 and Liu/Van Allen group assignments must be preserved across folds. The benchmarks use references under `references/`, including expression for external-transfer training, annotation maps, gene lists and the frozen ARCHS4 normalization reference.

## TCGA progression-free survival

The original 25-cancer benchmark uses the registered TCGA expression, PFS labels, and locked fold files documented in the frozen input inventory. Entries beginning with `../foundationDX_d64/` give their locations relative to M1000 in the hydrated layout. The workspace also has a separate `PFS_TCGA/` source label collection (32 CSVs). The expanded SKCM pipeline consumes `PFS_TCGA/pfs_SKCM.csv`, together with the primary, metastatic and annotation inputs pinned by `workflow/config/tcga_skcm.json`. Place authorized expression copies in `PFS_TCGA/skcm_source_expression/` using the registered filenames. The current SKCM benchmark includes 454 patients and 322 PFS events. [SKCM input contract](../survival_complete/workflow/config/tcga_skcm.json)

## Access and verification

The canonical survival split and detailed input manifests are `survival_complete/workflow/config/jobs.json` and `input_records.json`. The latter contains per-specimen filenames and 1,017 input records spanning the external TCGA inputs, Datasets, models and survival inputs. Its exact bytes and checksum are in the public inventory. For mutation, the protected `mutation_tasks/outputs/manifest/import_manifest.json` lists the complete 27,667-file imported benchmark, including 16 tumor-type TPM matrices. Restore controlled inputs from the originating study or its authorized project mirror.

Public aggregate checks and authorized reproduction commands are documented in the [survival guide](../survival_complete/PAPER_RELEASE.md) and [mutation guide](../mutation_tasks/README.md).
