# Paper figures

The panel index covers the numbered panels, fifteen supplements and three A4 layouts. Panels 1a, 2a and 4f use supplied PDF artwork. Supplementary 1 shows the selected three-probe training trajectory. The nine-page pretraining comparison has its own script and measured values. [Panel index](index.csv) · [Pretraining comparisons](../probes/pretraining_comparisons/three_probe_comparisons/README.md)

## Final A4 figures

| Figure | Artwork |
|---|---|
| 1 · Expression-based prediction and gene neighborhoods | [Figure 1 PDF](figures/Figure1.pdf) |
| 2 · Low-rank bilinear prediction | [Figure 2 PDF](figures/Figure2.pdf) |
| 4 · Cross-cohort survival prediction | [Figure 4 PDF](figures/Figure4.pdf) |

From the repository root, run `python -B figure_scripts/scripts/assemble_figures.py` in the figure environment. An individual figure can be selected by number, for example `python -B figure_scripts/scripts/assemble_figures.py 4`. Use `--output DIRECTORY` to place a fresh set of PDFs elsewhere. The assembly uses PyMuPDF to embed the supplied artwork and the four-comparator panel 2c as PDF objects. Figure 1 places panels a–g on one portrait A4 page. The survival comparison (b) sits on the left, with mutation pooling (c) and the mutation boxplots (d) stacked on the right. Figure 2 places the bilinear diagram (a) and mutation plot (b) side by side above the full-width TCGA comparison (c). Matplotlib draws the quantitative panels from their released plotting inputs, including the anonymous paired-tumor marks in 1g. Model, cohort and checkpoint labels appear alongside the plotted values. Figure 4b uses the 17 colon, sarcoma and melanoma external cohorts in the standalone Coxnet (4b), BulkRNABERT (4c) and BulkFormer (4d) tables. Figure 4c uses all 15 leave-one-dataset-out cohorts from the standalone 4e table. [Assembly script](scripts/assemble_figures.py) · [Environment requirements](../paper_release/requirements-figures.txt)

## Redraw from a clone

Run these commands from the repository root. Supply an empty or dedicated output directory. Commands also accept individual panel IDs, for example `redraw 1a 4e --output my_figures`.

```bash
python -B figure_scripts/paper.py list
python -B figure_scripts/paper.py verify-inputs
python -B figure_scripts/paper.py redraw --output my_figures
python -B figure_scripts/paper.py verify --output my_verified_figures
```

Set `RSCRIPT` to an Rscript executable if it is outside your PATH. Set `GS` to the Ghostscript executable if necessary. The Python process and R process can use separate environments. The tested Python environment used Python 3.11.14, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, Matplotlib 3.10.8, threadpoolctl 3.6.0 and Pillow 12.0.0. The supplied artwork and final assemblies use PyMuPDF 1.26.5. R used 4.4.3 with ggplot2 4.0.2, ggrepel 0.9.8 and scales 1.4.0. Verification used Ghostscript 10.07.0. The Python figure scripts import the original study plotting helpers under `probes/m1000_trajectory/code`.

`verify-inputs` checks the SHA‑256 of every plot input and saved PDF against [checksums.csv](checksums.csv). It also checks survival bar and cohort means, paired TCGA cancer means, and Supplementary 14 differences against their underlying scores. `verify` redraws each panel and compares the page count, size, text and pixels in page order. It copies the supplied panels from the checked references. The results in `verification.json` in the output directory record the largest pixel differences across a redrawn PDF's pages. At 110 dpi, the maximum permitted mean absolute RGB difference is 1.25 on a 0–255 scale, with at most 1.2% of pixels differing in luminance by more than 20. The pixel check allows small shifts in glyph placement and antialiasing between renderers. Plot-input checksums are exact.

## Recalculate plotting inputs

Restore the study outputs required by the panels of interest. For the survival panels also install survival 3.8.9, timeROC 0.4.1, jsonlite 2.0.0 and digest in the R environment. Run the existing full-source calculations against the files in their recorded locations, then independently compare the new public files with the release.

```bash
python -B figure_scripts/paper.py prepare --output rebuilt_inputs
python -B figure_scripts/paper.py verify-inputs --output rebuilt_inputs
```

| Standalone plots | Inputs used by the full calculation | Published plotting data |
|---|---|---|
| 1a | Supplied bulk-expression prediction schematic | Original vector PDF with a reproducible panel-letter edit |
| 4a | TCGA, colon, sarcoma and melanoma bilinear prediction tables and the external-validation design | Test-set horizons, support counts and AUCs, individual fold or cohort points, and equal-weight means |
| 1b | Saved fixed-Coxnet, BulkRNABERT and BulkFormer risks on matched TCGA folds and external cohorts | One row per model and held-out fold or cohort in each setting, including the horizon, support counts and TD-AUC |
| 1c, 2b | Mutation task deltas in `mutation_tasks/outputs/results/delta_vs_raw.csv` and the matching binned delta AUPRC file in `outputs/plots` | Matched cancer–mutation task points and bin means with standard deviations |
| 1d, Supplementary 15–16 | Mutation benchmark `outputs/results/all_summary_long.csv` on 100 matched tasks | Shared task-level mean AUPRC table. Supplementary 15 pairs the two raw-expression models. Supplementary 16 pairs four pooling heads on the FoundationDX encoder. |
| 2c | The standard 25-cancer TCGA benchmark predictions and fit coverage in `survival_complete/tcga/results`, including expanded SKCM. Comparators are fixed Coxnet, BulkRNABERT, M1000 mean pooling and BulkFormer | Matched fold AUCs, eligible fold counts, cancer means and shared delta bounds. The bilinear scores use epoch 10 and a rank selected from 16 and 32 by inner cross-validation |
| 1e, 1f | Paired `pathway_geometry.npz` in the 576k study export. 1e also uses matched epoch‑0 and epoch‑775 pathway-hit summaries | Gene-map coordinates, neighbor rates and pathway scatter values for 1e; STAT1 partner ranks and Reactome memberships for 1f |
| 1g, supplementary 2 | Saved pathway probe measurements at the two registered checkpoints, with the original 33-cancer cohort roster and bootstrap weights | For 1g, two cancer means, confidence intervals, axes, and a transparent 220-dpi artwork layer containing only the paired marks already displayed in the figure. The Git release contains no row-level tumor table. Supplementary 2 contains the cancer-by-pathway contrast matrix |
| 4b–4d | One-model external predictions and ComBat arms for breast, colon, sarcoma and melanoma. The scripts identify each baseline’s inputs | Matched cohort AUCs, support counts, arm differences and within-cancer means |
| 4e | Sarcoma and melanoma LODO job definitions and held-out predictions for both comparator correction arms | Held-out cohorts, shared study group identifiers, horizons, model AUCs and means |
| Supplementary 1, 3, 4 | The 576k trajectory results, retrieval summary and two colon CMS probe snapshots | The 84-position training curves and confidence intervals, gene partner retrieval curves, and subtype-level neighbor scores |
| Supplementary 5 | Epoch‑775 `config.json` and `MODEL_INFO.json` under `Pretraining` | Architecture, loss, parameter count and selected checkpoint |
| Supplementary 7 | The same Coxnet, BulkRNABERT and BulkFormer predictions as Figure 1b | Harrell’s C-index over full follow-up for 15 TCGA test folds and 17 external cohorts, each external cohort scored without ComBat and with pooled ComBat. The audit includes concordant, discordant and tied-risk pair counts for all 147 scores |
| Supplementary 9 | The same FoundationDX predictions as Figure 4a | Harrell’s C-index over full follow-up within each fold or external cohort, comparable-pair counts and equal-weight means |
| Supplementary 10–12 | The same 19 held-out cohorts and models as 4b (Coxnet), 4c (BulkRNABERT), and 4d (BulkFormer), respectively | Full-follow-up Harrell’s C-index by cohort, comparable-pair counts, and equal-weight within-cancer means |
| Supplementary 13 | The same 15 LODO cohorts and models as 4e, plus the saved Coxnet train-only ComBat fits | TD-AUC at the 4e cohort-specific horizons on page 1 and full-follow-up Harrell’s C-index on page 2 |
| Supplementary 14 | Direct, no-ComBat predictions from FoundationDX and its four comparators for the 19 external cohorts from 4b and the 15 LODO cohorts from 4e | Four matched cohort tables with model scores, support counts and differences from FoundationDX |
| Supplementary 17 | Standard epoch-10 TCGA PFS benchmark used in Figure 2c | Figure 2c fold counts and the FoundationDX and Coxnet cancer-level TD-AUCs |

In panels 1b and 4a and Supplementary Figures 7 and 9, each marker lies on its bar’s centerline. Close or identical scores can overlap. The mean is printed directly below each bar and gives equal weight to each of five TCGA folds or each external cohort within a cancer and correction arm. The C-index counts higher predicted risk as earlier failure and gives half credit to tied risk scores.

Panel 1b groups Coxnet, BulkRNABERT and BulkFormer by evaluation setting. It shows 147 held-out scores and 27 means and appears in the A4 assembly. Run `python -B figure_scripts/paper.py redraw 1b --output paper_outputs/figures` from the repository root to draw the panel from the public table. [Combined panel](figures/1b.pdf) · [Plot script](scripts/1b.R) · [Held-out scores](plot_data/1b_audit.csv)

Supplementary Figure 7 shows the same three models, patients and evaluation settings as Figure 1b. Each dot is Harrell’s C-index for one held-out fold or cohort, using all observed follow-up. Each of the 27 means gives its folds or cohorts equal weight. [Supplementary Figure 7](figures/supp7.pdf) · [Held-out scores and pair counts](plot_data/supp7_audit.csv)

Panel 2c places Coxnet, BulkRNABERT, M1000 mean pooling and BulkFormer beside the same FoundationDX score for each cancer. Rows are ordered by FoundationDX TD-AUC. Each bar shows FoundationDX minus comparator TD-AUC on a common scale from −0.25 to +0.25. A gray bar indicates that both unrounded scores are below 0.50. The highlighted mean weights cancers equally. A suffix such as 2/5 gives the number of eligible test folds under the five-case, five-control horizon rule. To redraw from the public tables, run `python -B figure_scripts/paper.py redraw 2c --output paper_redraw` from the repository root. [Figure 2c](figures/2c.pdf) · [Plot script](scripts/2c.R)

The Figure 2 cancer scores average the eligible fold AUCs at their held-out-fold horizons. The TCGA benchmark report in `survival_complete/tcga/results/metrics.csv` pools the same saved out-of-fold risks and scores them at one horizon per cancer.

In the supplementary figures, **FoundationDX** denotes the pretrained gene encoder paired with its supervised low-rank bilinear head. The **FoundationDX encoder** produces the 128-dimensional gene embeddings used for the pretraining probes and pooling comparisons.

The train-only Coxnet arm in Supplementary 13 used ComBat within each outer training split and scored each held-out dataset in its original feature coordinates. For each cohort, page 1 uses the same outcome-derived horizon for all arms, with at least ten cases and ten controls.

Supplementary 14 shows external TD-AUC, external Harrell’s C-index, LODO TD-AUC, and LODO Harrell’s C-index in that order. Each difference subtracts the comparator’s score from the FoundationDX score. Mean and max pooling use the same encoder checkpoint at step 558,000. The other two controls fit a bilinear Cox head to either the untrained encoder’s outputs (epoch 0) or fixed 128-dimensional random gene features. The random-projection arm scales a fixed vector for each gene by its expression, standardized using the training split. The same patients and outcomes enter every comparison. TD-AUC uses the Figure 4 cohort-specific horizons with at least ten cases and ten controls. C-index uses all observed follow-up. Highlighted within-cancer means give each cohort equal weight. The two Lagarde cohorts share a LODO fit and retain individual evaluation rows.

Supplementary 15 plots one point per TCGA cancer–mutation task. The x-axis gives raw-expression logistic regression’s mean trapezoidal AUPRC across five held-out folds, and the y-axis gives random forest’s mean over the same folds. Pearson and Spearman correlations are calculated across the 100 task pairs. The dashed diagonal marks equal AUPRC. [Supplementary Figure 15](figures/supp15.pdf) · [Plot script](scripts/supp15.R)

Supplementary 16 compares mean pooling, trainable attention, max pooling and pooling by multihead attention (PMA) on embeddings from the FoundationDX encoder at pretraining step 558,000. Each lower-triangle cell contains the same 100 cancer–mutation tasks, matched by ID. The diagonal shows the distributions of five-fold mean trapezoidal AUPRC with a common Gaussian kernel bandwidth. Upper-triangle cells give the Pearson correlations between heads. [Supplementary Figure 16](figures/supp16.pdf) · [Plot script](scripts/supp16.R)

Supplementary 17 plots one point per TCGA cancer. The x-axis counts observed progression-free survival (PFS) events across all five disjoint test folds, counting each patient once. The y-axis gives the Figure 2c FoundationDX minus Coxnet difference in mean TD-AUC. PCPG and THYM each contributed two eligible folds to TD-AUC, TGCT contributed four, and the other 22 cancers contributed five. The line gives the unweighted linear fit across 25 cancers, with a pointwise 95% confidence band for its mean. [Supplementary Figure 17](figures/supp17.pdf) · [Plot script](scripts/supp17.R)

Source prediction checks cover the endpoints, risk direction as supplied to the AUC calculation, fold or cohort membership, matched subjects across arms, support at the selected time horizon, and equal weighting of the applicable test sets. Panel 1b requires ten cases and ten controls. Panel 2c requires five of each and averages the eligible folds. Labels identify cancers with fewer than five. Public checksums bind the output to the data used for the paper. New source data or different numerical library versions can change the rebuilt values and should be investigated before replacing any released file.

## Survival cohort labels

The standalone plots 4b–4e and Supplementary 10–14 use the names METABRIC, SCAN-B and TCGA. The cancer headings identify the sarcoma and melanoma TCGA cohorts. Other published cohorts use first author and publication year. The two Lagarde cohorts share a source paper and use an accession suffix. The plotting CSVs record the original dataset identifiers in the `cohort` column.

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

The assemblies use supplied schematics for **1a** (bulk expression prediction) and **2a** (bilinear head). The assembly script crops both schematics and enlarges selected labels at print size. The stage and mismatch-repair comparison is available as standalone artwork. [Original workflow PDF](plot_data/bulk_expression_workflow.pdf) · [1a](figures/1a.pdf) · [2a](figures/2a.pdf) · [Standalone clinical comparison](figures/4f.pdf)
