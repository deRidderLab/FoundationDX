# FoundationDX survival benchmark

The paper evaluates 25 TCGA cancers with five-fold cross-validation, four TCGA-trained models on external cohorts (breast, colon, melanoma, and soft tissue sarcoma), and two leave-one-dataset-out studies (melanoma and sarcoma). The fixed elastic-net Cox model serves as the raw-expression comparator. The six external and leave-one-dataset-out studies also include the random-projection bilinear baseline.

| Public result | Contents |
| --- | --- |
| [Metrics](reports/metrics.csv) | Concordance, time-dependent AUC, horizon, and event counts for 1,349 cells |
| [Fit coverage](reports/fit_coverage.csv) | Training and scoring provenance for 1,829 fitted heads |
| [Equal-cohort means](reports/equal_cohort_means.csv) | Model comparisons over jointly evaluable cohorts |
| [TCGA concordance by fold](reports/tcga_cindex_by_fold.csv) | Held-out concordance for each cancer, model, and fold |
| [TCGA fold standardization](reports/tcga_fold_standardization.csv) | Risk-score means and standard deviations by fold |

Run `python -B workflow/benchmark.py verify --current` from this directory to check the public results. The [release guide](PAPER_RELEASE.md) describes the training schedules, cohort inputs, and checks for restored patient-level results. The [release receipt](provenance/current_results.json) identifies the files by SHA-256.
