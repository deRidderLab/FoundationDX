# FoundationDX survival benchmark

We used five-fold cross-validation to evaluate progression-free survival in 25 TCGA cancers. For breast cancer, colon cancer, melanoma, and soft tissue sarcoma, we trained each method on TCGA and evaluated the resulting models across external cohorts, with and without pooled ComBat. Melanoma and soft tissue sarcoma also have leave-one-dataset-out evaluations.

The raw-expression baseline is a fixed elastic-net Cox model (Coxnet). The external and leave-one-dataset-out evaluations also include a random-projection bilinear baseline.

## Paper TD-AUCs

**Use the tables in [`figure_scripts/plot_data`](../figure_scripts/plot_data/) for the paper’s time-dependent AUCs (TD-AUCs), evaluation horizons and model comparisons.** Each fold or cohort has a common horizon for every method evaluated on it.

| Paper result | Scores and evaluation horizons |
| --- | --- |
| Supplementary Figure 5A · TCGA progression-free survival | [Fold scores and horizons](../figure_scripts/plot_data/2c_folds.csv) and [means by cancer](../figure_scripts/plot_data/2c_pairs.csv). Each cancer mean gives equal weight to eligible folds. Across 25 cancers, 118 of 125 folds qualified. |
| Figures 1B and 4A · Transfer from TCGA | [Comparator scores](../figure_scripts/plot_data/1b_audit.csv) and [FoundationDX scores](../figure_scripts/plot_data/4a_audit.csv) for 15 TCGA test folds and 17 external cohorts, with both external ComBat settings. |
| Figure 4B · Matched external comparisons | [Coxnet](../figure_scripts/plot_data/4b_cohorts.csv), [BulkRNABERT](../figure_scripts/plot_data/4c_cohorts.csv) and [BulkFormer](../figure_scripts/plot_data/4d_cohorts.csv). Each table compares FoundationDX without ComBat (`m1000`) with a comparator without and with ComBat (`*_none` and `*_combat`). |

Figure 4B shows four colon, six soft tissue sarcoma and seven melanoma cohorts. The three comparison tables also include two breast cohorts. Exclude rows with `cancer = Breast` to reproduce the 17-cohort panel. [Supplementary Table 2](../Datasets/table_S2.md) describes all 19 cohorts and their endpoints.

The [figure scripts](../figure_scripts/scripts/survival_transfer.R) select a midpoint between consecutive distinct follow-up times in each held-out fold or cohort. They target 20% of patients as controls, rounded down, subject to minimum case and control counts. Figures 1B and 4 require at least ten of each. [Supplementary Figure 5A](../figure_scripts/scripts/tcga_fold_scores.R) requires five of each. The earliest eligible midpoint wins a tie. [Verification instructions](PAPER_RELEASE.md#check-the-public-results)

## Benchmark reports

The reports below retain the **historical TD-AUC calculation** for the original benchmark. It pools TCGA out-of-fold risks at one horizon per cancer and uses observed follow-up times or fixed breast cutoffs for external cohorts. These horizons can change which patients count as controls and which model has the higher TD-AUC. Harrell’s C-index uses full follow-up.

| Benchmark file | Contents |
| --- | --- |
| [Metrics](reports/metrics.csv) | C-index, historical TD-AUC (`estimate`) and horizon, patient and event counts |
| [Fit coverage](reports/fit_coverage.csv) | Training and scoring provenance for 1,829 fitted heads |
| [Equal-cohort means](reports/equal_cohort_means.csv) | C-index and historical TD-AUC means over jointly evaluable cohorts |
| [TCGA concordance by fold](reports/tcga_cindex_by_fold.csv) | Held-out concordance for each cancer, model, and fold |
| [TCGA fold standardization](reports/tcga_fold_standardization.csv) | Risk-score means and standard deviations by fold |

The [release guide](PAPER_RELEASE.md) covers checking the paper tables and benchmark reports, verifying saved predictions and fitted heads, and rerunning a study. [Benchmark SHA-256 receipt](provenance/current_results.json)
