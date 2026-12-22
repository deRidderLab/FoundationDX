# FoundationDX survival benchmark

We used five-fold cross-validation to evaluate progression-free survival in 25 TCGA cancers. For breast cancer, colon cancer, melanoma, and soft tissue sarcoma, we trained each method on TCGA and evaluated the resulting models across external cohorts, with and without pooled ComBat. Melanoma and soft tissue sarcoma also have leave-one-dataset-out evaluations.

The raw-expression baseline is a fixed elastic-net Cox model (Coxnet). The external and leave-one-dataset-out evaluations also include a random-projection bilinear baseline.

| Public result | Contents |
| --- | --- |
| [Metrics](reports/metrics.csv) | C-index, time-dependent AUC, evaluation horizon, and patient and event counts |
| [Fit coverage](reports/fit_coverage.csv) | Training and scoring provenance for 1,829 fitted heads |
| [Equal-cohort means](reports/equal_cohort_means.csv) | Model comparisons over jointly evaluable cohorts |
| [TCGA concordance by fold](reports/tcga_cindex_by_fold.csv) | Held-out concordance for each cancer, model, and fold |
| [TCGA fold standardization](reports/tcga_fold_standardization.csv) | Risk-score means and standard deviations by fold |

The TCGA metrics table pools out-of-fold risks and calculates time-dependent AUC at one horizon per cancer. Supplementary Figure 5A averages AUCs from eligible folds at their fold-specific held-out horizons. [Paper figure guide](../figure_scripts/README.md#recalculate-plotting-inputs)

Run `python -B workflow/benchmark.py verify --current` from this directory in a Python environment with NumPy and pandas to check the public tables. The release guide also covers verifying saved predictions and fitted heads and rerunning a study. [Release guide](PAPER_RELEASE.md) · [SHA-256 receipt](provenance/current_results.json)
