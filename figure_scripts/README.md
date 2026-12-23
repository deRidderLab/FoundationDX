# Paper figures

Use this guide to redraw the paper panels and the A4 layouts for Figures 1, 2 and 4. Run `python -B figure_scripts/scripts/assemble_supplements.py` from the repository root to rebuild all seven supplements in `paper_outputs/supp_combined/`. The [supplement guide](supp_combined/README.md#figure-numbering) maps the original panel IDs to the manuscript figure numbers. Panels 1a and 2c use editable vector artwork. Panel 4f is standalone artwork. The [standalone probe PDF](figures/supp1.pdf) combines the two-probe trajectory on page 1 with [nine design comparisons](figures/supp1.pdf#page=2) on pages 2–10. [Panel index](index.csv) · [Pretraining comparisons](../probes/pretraining_comparisons/two_probe_comparisons/README.md)

## Final A4 figures

| Figure | Artwork |
|---|---|
| 1 · Expression-based prediction and gene neighborhoods | [Figure 1 PDF](figures/Figure1.pdf) |
| 2 · Pooling and low-rank bilinear prediction | [Figure 2 PDF](figures/Figure2.pdf) |
| 4 · Cross-cohort survival prediction | [Figure 4 PDF](figures/Figure4.pdf) |

After setting up the figure environment below, run this from the repository root to assemble Figure 1 in a separate directory.

```bash
python -B figure_scripts/scripts/assemble_figures.py 1 --output paper_outputs/assemblies
```

Omit the figure number to assemble Figures 1, 2 and 4.

The individual files for Figures 1 and 2 follow the printed letters. The source tables retain their original IDs. Use the panel IDs in the first column with `paper.py`.

| Panel | Content | Plot input |
|---|---|---|
| 1a | Prediction workflow | [Editable vector diagram](plot_data/bulk_expression_workflow.svg) |
| 1b | Matched survival comparisons | `1b_audit.csv` |
| 1c | Reactome pathway scatter | `1c.json` |
| 1d | Aligned t-SNE maps of 10,659 genes with five disjoint Reactome pathways highlighted | `1d_gene_map.json` |
| 1e | STAT1 neighbor ranks | `1d.json` |
| 1f | Respiratory electron transport in renal tumors | `1f.json`, `1f_paired_marks.png` |
| 2a, 2b | Mutation differences for pooling and distributions across methods | `1e.json`, `1g_scores.csv` |
| 2c | Low-rank bilinear head and gene contributions | [Editable vector diagram](plot_data/bilinear_head.svg) |
| 2d | FoundationDX mutation differences | `2b.json` |
| 2e | TCGA progression-free survival HRs and a separate comparison of continuous risk scores | `2e_hr_axes.csv`, `2e_hr_folds.csv`, `2e_hr_estimates.csv`, `2e_hr_pairs.csv`, `2e_continuous_scores.csv` |
| `supp4` (combined S5) | TCGA TD-AUC on page 1 and Harrell’s C-index on page 2 | Original `2c_*.csv` and `supp4_*.csv` tables, respectively |

The A4 assemblies and their standalone panels follow the typography of [Figure 3](figures/Figure3_v2.pdf). The plotting scripts use PDF Helvetica for ordinary text and Helvetica Bold for headings. Main axis titles are 8.5 pt, ticks and legends 7 pt, small annotations 6.3 pt and larger headings 9.4 pt. The regular 12 pt Myriad Pro panel letters use the embedded A–F glyphs from the supplied PDF. Keep this PDF in `figures/` for redraws. Mathematical symbols in Figure 2 use additional glyphs from DejaVu Sans and Symbol.

Figure 4A summarises the TCGA and external TD-AUCs for FoundationDX. Figure 4B displays 17 external cohorts from the standalone Coxnet (4b), BulkRNABERT (4c) and BulkFormer (4d) tables. Both panels show colon cancer, soft tissue sarcoma and melanoma in that order. Each cancer mean gives its cohorts equal weight. [Assembly script](scripts/assemble_figures.py) · [Environment requirements](../paper_release/requirements-figures.txt)

## Set up the figure environment

In a Python 3.11 environment, install the pinned packages from the repository root.

```bash
python -m pip install -r paper_release/requirements-figures.txt
```

For the R panels, use R with Cairo support and install `ggplot2` and `scales`. The paper figures used R 4.4.3, ggplot2 4.0.2 and scales 1.4.0. The main R panels and the standalone `supp4` source for S5 also use the Python assembly environment for final typography and PDF assembly. The `paper.py` driver passes its own executable automatically. When running an R panel directly, set `M1000_FIGURE_PYTHON` to that environment’s Python executable. The standalone supplements retain their original fonts. The [combined supplements](supp_combined/README.md) use embedded Nimbus Sans with 10 pt bold panel letters and headings, 9 pt labels and 8 pt table entries and ticks. The standalone architecture title is 12 pt. Set `RSCRIPT` to the Rscript executable if it is outside your PATH. PDF comparison uses Ghostscript 10.07.0. Set `GS` if Ghostscript is outside your PATH.

## Redraw from a clone

The clone includes the reference PDFs and the plotting tables needed for these commands. Run from the repository root and use a separate output directory. You can also select panels by ID, for example `redraw 1a 4b --output my_figures`.

```bash
python -B figure_scripts/paper.py list
python -B figure_scripts/paper.py verify-inputs
python -B figure_scripts/paper.py redraw --output my_figures
python -B figure_scripts/paper.py verify --output my_verified_figures
```

`verify-inputs` checks the SHA‑256 of every plot input and saved PDF against [checksums.csv](checksums.csv). It also checks survival bar and cohort means, the TCGA hazard ratio differences in Figure 2E, and the paired cancer means in the standalone `supp4` source for S5. `verify` redraws each panel and compares the page count, size, text and pixels in page order. It records the largest pixel differences across a PDF's pages in `verification.json` in the output directory. At 110 dpi, the maximum permitted mean absolute RGB difference is 1.25 on a 0–255 scale, with at most 1.2% of pixels differing in luminance by more than 20. The pixel check allows small shifts in glyph placement and antialiasing between renderers. Plot-input checksums are exact.

## Recalculate plotting inputs

Rebuilding Figure 2E and the `supp4` source for S5 requires the saved TCGA predictions and their original fit records. Restore them to the paths in the survival release receipt. Figure 2E checks the saved fold means and sample standard deviations in `tcga_fold_standardization.csv`. The `supp4` script checks the saved TCGA C-index table. Use `survival` (tested with 3.8.9), `timeROC` (0.4.1), `jsonlite` (2.0.0), and `digest` in the R environment. [Access and restoration instructions](../survival_complete/PAPER_RELEASE.md#check-a-hydrated-installation)

```bash
python -B figure_scripts/paper.py prepare 2e supp4 --output rebuilt_inputs
python -B figure_scripts/paper.py verify-inputs 2e supp4 --output rebuilt_inputs
```

| Standalone plots | Inputs used by the full calculation | Published plotting data |
|---|---|---|
| 1a | Supplied bulk-expression prediction schematic | Editable SVG with live text and the original Illustrator icons |
| 4a | TCGA, colon, sarcoma and melanoma bilinear prediction tables and the external-validation design | Test-set horizons, support counts and AUCs, individual fold or cohort points, and equal-weight means |
| 1b | Saved fixed-Coxnet, BulkRNABERT and BulkFormer risks on matched TCGA folds and external cohorts | One row per model and held-out fold or cohort in each setting, including the horizon, support counts and TD-AUC |
| 2a, 2d | Mutation task deltas in `mutation_tasks/outputs/results/delta_vs_raw.csv` and the matching binned delta AUPRC file in `outputs/plots` | Matched cancer–mutation task points and bin means with standard deviations |
| 2b, Supplementary 15–16 | Mutation benchmark `outputs/results/all_summary_long.csv` on 100 matched tasks | Shared task-level mean AUPRC table. Supplementary 15 pairs the two raw-expression models. Supplementary 16 pairs four pooling heads on the FoundationDX encoder. |
| 2c | Supplied bilinear diagram | The [print-size SVG](plot_data/bilinear_head.svg) contains the matrices, token contributions and illustrative risk groups. The [panel script](scripts/2c.py) sets selectable type. |
| 2e | The standard 25-cancer TCGA benchmark predictions and fit coverage in `survival_complete/tcga/results`, including expanded SKCM. Comparators are fixed Coxnet, BulkRNABERT, mean pooling and BulkFormer | 625 fold medians and risk-group counts, plus 125 pooled HRs with 95% confidence intervals. Each bilinear head uses ten downstream training epochs and the rank selected from 16 and 32 by inner cross-validation |
| 1c, 1e | Paired `pathway_geometry.npz` in the 576k study export and matched epoch‑0 and epoch‑775 pathway-hit summaries | Pathway scatter values for 1c and STAT1 partner ranks and Reactome memberships for 1e |
| 1d | `pathway_geometry_all.npz` in the same 576k export, the original checkpoint and tumor identities in `pathway_geometry.npz`, and the study Reactome membership matrix | Gene names, pathway assignments, paired t-SNE coordinates, and five nearest neighbors per gene at each checkpoint |
| 1f, Supplementary 2 | Saved pathway probe measurements at the two registered checkpoints, with the original 33-cancer cohort roster and bootstrap weights | For 1f, two cancer means, confidence intervals, axes, and a transparent 220-dpi artwork layer containing only the paired marks already displayed in the figure. The Git release contains no row-level tumor table. Supplementary 2 contains the cancer-by-pathway contrast matrix. |
| 4b–4d | One-model external predictions and ComBat arms for breast, colon, sarcoma and melanoma. The scripts identify each baseline’s inputs | Matched cohort AUCs, support counts, arm differences and within-cancer means |
| Supplementary 1 | The 576k trajectory and saved pretraining comparisons | Page 1 uses 588 measurements at 84 checkpoints. Pages 2–10 use 630 measurements across 15 models at six checkpoints. |
| [Supplementary 1 compact](figures/supp1_compact.pdf) | The same configurations at 36,000 updates and [patient ordering counts](plot_data/supp1_compact_ordering.csv) | Ten comparisons across eight design choices. **Pretraining objective** compares the combined objective with reconstruction alone and JEPA alone. **View configuration** includes the disjoint 70/30 split. |
| [Supplementary 1 with standardized gaps](figures/supp1_new.pdf) | The original pathway scores and [paired gap statistics](plot_data/supp1_new_gaps.csv) | The 128D trajectory and nine design comparisons. The two lower panels show the patient and cancer gaps in units of their respective sample SDs. |
| [Compact version with standardized gaps](figures/supp1_compact_new.pdf) | The same scores at 36,000 updates | Nine contrasts across eight design choices. The two rightmost columns show the tested setting minus the alternative for each standardized gap. |
| Supplementary 3 | Gene partner retrieval summary | Reactome and KEGG gene partner retrieval curves |
| Supplementary 4 | The same TCGA PFS predictions and epoch-10 fits as Figure 2E | Page 1 gives TD-AUC across 118 eligible test folds. Page 2 gives Harrell’s C-index over full follow-up across all 125 test folds. Both pages include cancer means. |
| Supplementary 5 | Epoch‑775 `config.json` and `MODEL_INFO.json` under `Pretraining` | Architecture, loss, parameter count and selected checkpoint |
| Supplementary 7 | The same Coxnet, BulkRNABERT and BulkFormer predictions as Figure 1b | Harrell’s C-index over full follow-up for 15 TCGA test folds and 17 external cohorts, each external cohort scored in the “No ComBat” and “ComBat” arms. The audit includes concordant, discordant and tied-risk pair counts for all 147 scores |
| Supplementary 9 | The same FoundationDX predictions as Figure 4a | Harrell’s C-index over full follow-up within each fold or external cohort, comparable-pair counts and equal-weight means |
| Supplementary 10–12 | The same 19 held-out cohorts and models as 4b (Coxnet), 4c (BulkRNABERT), and 4d (BulkFormer), respectively | Full-follow-up Harrell’s C-index by cohort, comparable-pair counts, and equal-weight within-cancer means |

For Supplementary 1 compact, `python -B figure_scripts/paper.py prepare supp1_compact --output rebuilt_inputs` reads the saved matching arrays from the hydrated probe export. It averages energy across five shared gene partitions per patient, then tests whether self energy is strictly below same-cancer energy and same-cancer energy is strictly below other-cancer energy. The plot input contains counts by model, energy definition and cancer for 32 patients in each of 33 cancers. The last column reports the tested setting minus the alternative in percentage points.

The six unmarked patient-matching values use only the centroid alignment component, one quarter of the mean squared difference between the two projected view embeddings. The four values marked with an asterisk use each model’s original matching energy on both sides of the comparison. Reconstruction alone lacks an alignment term, predictor models use a different alignment function, and the 128D archive at 36,000 updates contains only combined energies. The script checks the expected coverage of both measures before drawing. Run `python -B figure_scripts/paper.py redraw supp1_compact --output my_figures` to draw the compact figure. The [encoder diagram in S1](supp_combined/Supplementary%20Figure%201%20-%20encoder%20architecture.pdf) uses the standalone `supp5` artwork. [S2](supp_combined/Supplementary%20Figure%202%20-%20pretraining%20choices%20and%20objectives.pdf) pairs the compact comparison in panel A with the Reactome and KEGG plots from [page 2 of the full comparison PDF](figures/supp1.pdf#page=2) in panel B.

Run `python -B figure_scripts/paper.py redraw supp1_new supp1_compact_new --output my_figures` to draw the two standardized versions. To rebuild their shared inputs from saved patient scores and matching arrays, run `python -B figure_scripts/paper.py prepare supp1_new --output rebuilt_inputs`. This calculation requires no encoder weights. The 84 checkpoints of the 128D trajectory include all six used in the width comparison. Together with 14 other models at six checkpoints each, this gives 168 distinct model–checkpoint combinations and 336 gap estimates.

At each checkpoint, average the five masks for each patient. Subtract self energy from same-cancer energy for the patient gap and same-cancer energy from other-cancer energy for the cancer gap. Compute `d_z = mean(gap) / sample_sd(gap)` separately for each model and gap across 1,056 patients, using the sample SD with denominator 1,055. The compact figure subtracts the two models’ unrounded standardized values. These descriptive measures are invariant to a common positive rescaling of the energies within a model. The objective and alignment method still determine what the energy measures.

In panels 1b and 4a and combined Supplementary Figure 6 (sources `supp7` and `supp9`), each marker lies on its bar’s centerline. Close or identical scores can overlap. The mean is printed directly below each bar and gives equal weight to each of five TCGA folds or each external cohort within a cancer and correction arm. The C-index counts higher predicted risk as earlier failure and gives half credit to tied risk scores.

Panel 1b groups Coxnet, BulkRNABERT and BulkFormer by evaluation setting. It shows 147 held-out scores and 27 means and appears in the A4 assembly. Run `python -B figure_scripts/paper.py redraw 1b --output paper_outputs/figures` from the repository root to draw the panel from the public table. [Combined panel](figures/1b.pdf) · [Plot script](scripts/1b.R) · [Held-out scores](plot_data/1b_audit.csv)

The source panel `supp7` appears in combined Supplementary Figure 6A and shows the same three models, patients and evaluation settings as Figure 1B. Each dot is Harrell’s C-index for one held-out fold or cohort, using all observed follow-up. Each of the 27 means gives its folds or cohorts equal weight. [Standalone C-index panel](figures/supp7.pdf) · [Held-out scores and pair counts](plot_data/supp7_audit.csv)

### TCGA progression-free survival

[Figure 2E](figures/2e.pdf) orders 25 cancers by decreasing FoundationDX (FDX) hazard ratio (HR). Each model contributes one held-out prediction per patient across five folds. **N/events** covers all 9,661 patients and 3,968 events. All 125 test folds contribute.

For each cancer and model, the [scoring code](scripts/tcga_fold_scores.R) calculates the median predicted risk separately within each held-out fold. Patients scoring above their fold’s median enter the high-risk group. Patients scoring at or below it enter the low-risk reference group. We then pool these group assignments across the five folds. The [fold audit](plot_data/2e_hr_folds.csv) reports the median on the original risk scale, ties, patient counts and events for each fold, along with the mean and sample standard deviation used to standardize continuous scores.

We fit one unstratified Cox model, `Surv(time, event) ~ high`, over full follow-up for each cancer and model, using Efron ties and retaining day-zero observations. Both groups must have an event while someone in the other group remains at risk. A nonestimable fit or a fitting warning stops the calculation. The [125 pooled estimates](plot_data/2e_hr_estimates.csv) include model-based 95% Wald intervals for individual HRs.

The [Figure 2E script](scripts/2e.R) subtracts each comparator’s [unrounded HR](plot_data/2e_hr_pairs.csv) from the FDX HR. All four columns use a common scale from −2 to +2 with 4 mm between columns. Green indicates a higher HR for FDX and red a higher HR for the comparator. Gray indicates that both HRs are below 1. The bottom row averages the differences across the 25 cancers with equal weight.

The [continuous-score comparison](plot_data/2e_continuous_scores.csv) below the HR axis tests a separate question about fit to patient outcomes. For each model we standardize scores within each cancer and held-out fold and fit `Surv(time, event) ~ score + strata(cancer)` with Efron ties. The 25 cancers have separate baseline hazards. Patients from all five folds within each cancer share a risk set when at risk at the same time. We subtract each comparator’s maximized log partial likelihood from the FDX value.

We resample patients with replacement within each cancer and fold, keeping all five predictions and the outcome together. Each of 10,000 draws (seed 20261221) repeats the standardization and fits one slope per model. The two-sided bootstrap *P* value is one plus the number of absolute centered bootstrap differences at least as large as the absolute observed difference, divided by 10,001. We apply Holm’s correction to the four comparisons. The pointwise 95% intervals use the 95th percentile of the absolute centered differences. This exploratory analysis conditions on the saved predictions and evaluates the slopes on the patients used to fit them. The *P* values apply only to continuous-score fit.

To resume an interrupted 2E calculation, set `M1000_TCGA_BOOTSTRAP_DIR` to an existing working directory before running `prepare`. Every 200 draws the script saves the aggregate differences and random number generator state. It reuses a checkpoint only when the data, calculation, seed and software versions match.

[Combined Supplementary Figure 5](supp_combined/Supplementary%20Figure%205%20-%20TCGA%20progression-free%20survival.pdf) gives both discrimination measures in descending order of FDX TD-AUC. Bars show FDX minus comparator, with gray for two unrounded scores below 0.50. The highlighted row averages the 25 cancer differences equally.

- [Page 1](figures/supp4.pdf#page=1) averages [TD-AUC](plot_data/2c_folds.csv) across eligible test folds within each cancer. The horizon is the earliest midpoint between distinct follow-up times that comes closest to retaining 20% of the test fold as controls, rounded down, subject to at least five cases and five controls. All models share the same horizon in a fold. A suffix such as 2/5 gives the number of eligible folds. Overall, 118 of 125 qualify. The [historical benchmark metrics](../survival_complete/reports/metrics.csv) pool out-of-fold risks at one horizon per cancer. Use the [paper tables](../survival_complete/README.md#paper-td-aucs) to reproduce the figures.
- [Page 2](figures/supp4.pdf#page=2) averages [Harrell’s C-index](plot_data/supp4_folds.csv) over all five test folds within each cancer using full follow-up. Each fold has equal weight.

Run `python -B figure_scripts/paper.py redraw 2e supp4 --output paper_redraw` from the repository root to regenerate both PDFs.

### Transfer and supplementary panels

In the supplementary figures, **FoundationDX** denotes the pretrained gene encoder paired with its supervised low-rank bilinear head. The **FoundationDX encoder** produces the 128-dimensional gene embeddings used for the pretraining probes and pooling comparisons.

Use the [paper TD-AUC tables](../survival_complete/README.md#paper-td-aucs) for Figures 1B and 4. The [shared scoring script](scripts/survival_transfer.R) selects a separate horizon for each held-out fold or cohort. The target number of controls is 20% of the test cohort size rounded down, with a minimum of 10. The scorer chooses the midpoint between consecutive distinct times that comes closest to this target while retaining at least 10 cases and 10 controls. The earliest midpoint wins a tie. Every model uses the same patients and horizon. Tied observations can prevent an exact 20% split. In GSE33113, 49 of 88 patients share the last follow-up time at 36 months. The supported cutoff is 35.9712525 months, with 17 cases and 49 controls. The historical benchmark cutoff at 36 months has no controls. The paper calculation uses the saved held-out risks and outcomes.

Supplementary 15 plots one point per TCGA cancer–mutation task. The x-axis gives raw-expression logistic regression’s mean trapezoidal AUPRC across five held-out folds, and the y-axis gives random forest’s mean over the same folds. Pearson and Spearman correlations are calculated across the 100 task pairs. The dashed diagonal marks equal AUPRC. [Supplementary Figure 15](figures/supp15.pdf) · [Plot script](scripts/supp15.R)

Supplementary 16 compares mean pooling, trainable attention, max pooling and pooling by multihead attention (PMA) on embeddings from the FoundationDX encoder at pretraining step 558,000. Each lower-triangle cell contains the same 100 cancer–mutation tasks, matched by ID. The diagonal shows the distributions of five-fold mean trapezoidal AUPRC with a common Gaussian kernel bandwidth. Upper-triangle cells give the Pearson correlations between heads. [Supplementary Figure 16](figures/supp16.pdf) · [Plot script](scripts/supp16.R)

Source prediction checks cover endpoints, risk direction, fold or cohort membership, matched subjects across arms and metric eligibility. The TD-AUC horizon requires ten cases and ten controls in panel 1b and five of each in Supplementary Figure 5A. HR and C-index use full follow-up. Figure 2E estimates a single HR from all five test folds per cancer and model. Supplementary Figure 5 averages eligible folds equally and identifies cancers with fewer than five eligible folds. Public checksums bind the output to the data used for the paper. New source data or different numerical library versions can change the rebuilt values and should be investigated before replacing any released file.

## Survival cohort labels

The standalone plots 4b–4d and Supplementary 10–12 use the names METABRIC and SCAN-B for the breast cancer cohorts. Other published cohorts use first author and publication year. The two Lagarde cohorts share a source paper and use an accession suffix. The plotting CSVs record the original dataset identifiers in the `cohort` column.

In Figure 4B and combined Supplementary Figure 7, **N/events** gives each external cohort’s sample count and observed event count over full follow-up. The standalone main panels show the same counts after the cohort names.

| Cohort ID | Figure label | Source |
|---|---|---|
| METABRIC | METABRIC | [Curtis 2012](https://pubmed.ncbi.nlm.nih.gov/22522925/) |
| SCANB_GSE96058 | SCAN-B | [Brueffer 2018](https://doi.org/10.1200/PO.17.00135) |
| GSE14333 | Jorissen 2009 | [NCBI BioProject](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA111511) |
| GSE33113 | de Sousa e Melo 2011 | [Original study](https://pubmed.ncbi.nlm.nih.gov/22056143/) |
| GSE39582 | Marisa 2013 | [Original study](https://pubmed.ncbi.nlm.nih.gov/23700391/) |
| SILU | Roelands 2023 | [Sidra-LUMC AC-ICAM study](https://pubmed.ncbi.nlm.nih.gov/37202560/) |
| GSE21050 | Chibon 2010 | [Original study](https://doi.org/10.1038/nm.2174) |
| GSE271517 | Chen 2024 | [Original study](https://pubmed.ncbi.nlm.nih.gov/39257029/) |
| GSE30929 | Gobble 2011 | [Original study](https://pubmed.ncbi.nlm.nih.gov/21335544/) |
| GSE40018 | Lagarde 2013 (GSE40018) | [Shared GEO SuperSeries](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40025) |
| GSE40021 | Lagarde 2013 (GSE40021) | [Shared GEO SuperSeries](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40025) |
| GSE72545 | Okada 2016 | [Original study](https://pubmed.ncbi.nlm.nih.gov/27577794/) |

## Supplied artwork

The editable [1A workflow](plot_data/bulk_expression_workflow.svg) was adapted from the Illustrator export `1a copy.svg`. It retains the original shapes and colors. The renderer in `scripts/1a.py` sets the SVG text in Helvetica and preserves the vector paths.

The [2C artwork](plot_data/bilinear_head.svg) was adapted from [the supplied PDF](figures/figure2C_new.pdf). Red outlines connect the same gene in the projection and weight matrices to its contribution to the score. The [2C script](scripts/2c.py) renders the 101.5 × 69 mm diagram with Helvetica labels and DejaVu Sans Greek symbols. The A4 assembly replaces the standalone panel letter and places the artwork at 100% scale. [Original workflow PDF](plot_data/bulk_expression_workflow.pdf) · [1a](figures/1a.pdf) · [2c](figures/2c.pdf) · [Standalone clinical comparison](figures/4f.pdf)
