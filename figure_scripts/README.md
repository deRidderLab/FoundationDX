# Paper figures

The panel index lists the 16 numbered panels and thirteen supplements with redraw scripts and public inputs. Three additional numbered panels use supplied PDF artwork. Supplementary 1 shows the selected three-probe training trajectory. The nine-page axis comparison has its own script and measured values. [Panel index](index.csv) · [Axis comparison](../probes/axis_models/three_probe_comparisons/README.md)

## Final A4 figures

| Figure | Artwork | Manuscript caption |
|---|---|---|
| 1 · Survival transfer and mutation classification | [Figure 1 PDF](figures/Figure1.pdf) | [Figure 1 caption](figures/Figure1.md) |
| 2 · Low-rank bilinear prediction | [Figure 2 PDF](figures/Figure2.pdf) | [Figure 2 caption](figures/Figure2.md) |
| 4 · Cross-cohort survival prediction | [Figure 4 PDF](figures/Figure4.pdf) | [Figure 4 caption](figures/Figure4.md) |

From the repository root, run `python -B figure_scripts/scripts/assemble_figures.py` in the figure environment. An individual figure can be selected by number, for example `python -B figure_scripts/scripts/assemble_figures.py 4`. Use `--output DIRECTORY` to place a fresh set of PDFs elsewhere. The assembly uses PyMuPDF to embed the original artwork and the joined 2c–2e panel as PDF objects. Matplotlib draws the reflowed quantitative panels from their released tables. Each caption is an independently editable Markdown file. [Assembly script](scripts/assemble_figures.py) · [Environment requirements](../paper_release/requirements-figures.txt)

## Redraw from a clone

Run these commands from the repository root. Supply an empty or dedicated output directory. Commands also accept individual panel IDs, for example `redraw 1a 4e --output my_figures`.

```bash
python -B figure_scripts/paper.py list
python -B figure_scripts/paper.py verify-inputs
python -B figure_scripts/paper.py redraw --output my_figures
python -B figure_scripts/paper.py verify --output my_verified_figures
```

Set `RSCRIPT` to an Rscript executable if it is outside your PATH. Set `GS` to the Ghostscript executable if necessary. The Python process and R process can use separate environments. The tested Python environment used Python 3.11.14, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, Matplotlib 3.10.8, threadpoolctl 3.6.0, Pillow 12.0.0 and PyMuPDF 1.26.5. R used 4.4.3 with ggplot2 4.0.2, ggrepel 0.9.8 and scales 1.4.0. Verification used Ghostscript 10.07.0. The Python figure scripts import the original study plotting helpers under `probes/m1000_trajectory/code`.

`verify-inputs` checks the SHA-256 and size of each indexed PDF and plotting input. It also checks survival bar and cohort means, paired TCGA cancer means, and Supplementary 14 differences against their underlying scores. The index covers 29 data-derived panels, three supplied PDFs, the joined 2c–2e layout and the three A4 assemblies. [Checksums](checksums.csv)

`verify` redraws the quantitative panels and four layouts and compares page count, size, text and pixels in page order. At 110 dpi, the maximum permitted mean absolute RGB difference is 1.25 on a 0–255 scale, with at most 1.2% of pixels differing in luminance by over 20. The three supplied panels are copied from their checked sources and verified byte for byte. The command records results for each item in `verification.json` in the output directory.

## Recalculate plotting inputs

Restore the study outputs required by the panels of interest. For the survival panels also install survival 3.8.9, timeROC 0.4.1, jsonlite 2.0.0 and digest in the R environment. Run the existing full-source calculations against the files in their recorded locations, then independently compare the new public files with the release.

```bash
python -B figure_scripts/paper.py prepare --output rebuilt_inputs
python -B figure_scripts/paper.py verify-inputs --output rebuilt_inputs
```

| Panels | Inputs used by the full calculation | Published plotting data |
|---|---|---|
| 1a, 1b, 4a | TCGA, colon, sarcoma and melanoma prediction tables and the external-validation design; 1a uses the fixed-Coxnet prediction branch | Test-set horizons, support counts and AUCs, individual fold or cohort points, and equal-weight means |
| 1d, 2b | Mutation task deltas in `mutation_tasks/outputs/results/delta_vs_raw.csv` and the matching binned delta AUPRC file in `outputs/plots` | Matched cancer–mutation task points and bin means with standard deviations |
| 1e | Mutation benchmark `outputs/results/all_summary_long.csv` on 100 matched tasks | Task-level mean AUPRC by method |
| 2c, 2d, 2e | The standard 25-cancer TCGA benchmark predictions and fit coverage in `survival_complete/tcga/results`, including expanded SKCM. Comparator arms are fixed Coxnet, BulkRNABERT and M1000 mean pooling respectively | Matched fold AUCs, eligible fold counts, cancer means and shared delta bounds. Each bilinear head trains for ten epochs and the rank selected from 16 and 32 by inner cross-validation |
| 3a, 3b | Paired `pathway_geometry.npz` in the 576k study export. 3a also uses matched epoch‑0 and epoch‑775 pathway-hit summaries | Gene-map coordinates, neighbor rates and pathway scatter values for 3a; STAT1 partner ranks and Reactome memberships for 3b |
| 3c, supplementary 2 | Saved pathway probe measurements at the two registered checkpoints, with the original 33-cancer cohort roster and bootstrap weights | For 3c, two cancer means, confidence intervals, axes, and a transparent 220-dpi artwork layer containing only the paired marks already displayed in the figure. The Git release contains no row-level tumor table. Supplementary 2 contains the cancer-by-pathway contrast matrix |
| 4b–4d | One-model external predictions and ComBat arms for breast, colon, sarcoma and melanoma; baseline-specific source paths are in the scripts | Matched cohort AUCs, support counts, arm differences and within-cancer means |
| 4e | Sarcoma and melanoma LODO job definitions and held-out predictions for both comparator correction arms | Held-out cohorts, shared study group identifiers, horizons, model AUCs and means |
| Supplementary 1, 3, 4 | The 576k trajectory results, retrieval summary and two colon CMS probe snapshots | The 84-position training curves and confidence intervals, gene partner retrieval curves, and subtype-level neighbor scores |
| Supplementary 5 | Epoch‑775 `config.json` and `MODEL_INFO.json` under `Pretraining` | Architecture, loss, parameter count and selected checkpoint |
| Supplementary 7–9 | The same held-out predictions as 1a (fixed Coxnet), 1b (BulkRNABERT), and 4a (M1000 bilinear), respectively | Harrell’s C-index over the full follow-up within each fold or external cohort, comparable-pair counts, and equal-weight means |
| Supplementary 10–12 | The same 19 held-out cohorts and models as 4b (Coxnet), 4c (BulkRNABERT), and 4d (BulkFormer), respectively | Full-follow-up Harrell’s C-index by cohort, comparable-pair counts, and equal-weight within-cancer means |
| Supplementary 13 | The same 15 LODO cohorts and models as 4e, plus the saved Coxnet train-only ComBat fits | TD-AUC at the 4e cohort-specific horizons on page 1 and full-follow-up Harrell’s C-index on page 2 |
| Supplementary 14 | Direct, no-ComBat M1000 and random-projection predictions for the 19 external cohorts from 4b and the 15 LODO cohorts from 4e | Four matched cohort tables with model scores, support counts and differences from pretrained bilinear |

In 1a, 1b, 4a, and supplementary 7–9, each marker lies on its bar’s centerline. Close or identical scores can overlap. The mean is printed directly below each bar and gives equal weight to each of five TCGA folds or each external cohort within a cancer and correction arm. The C-index counts higher predicted risk as earlier failure and gives half credit to tied risk scores.

The [combined 2c–2e PDF](figures/2c-e.pdf) places all three comparators in one block with shared cancer labels and an absolute TD-AUC column labeled FoundationDX. The rows are ordered by bilinear TD-AUC. Each bar shows bilinear minus comparator TD-AUC on a common scale from −0.20 to +0.20. A gray bar indicates that both unrounded TD-AUCs for that comparison are below 0.50. The highlighted mean weights the 25 cancer-level differences equally. A suffix such as 2/5 gives the number of eligible test folds under the five-case, five-control horizon rule. From the repository root, run `Rscript figure_scripts/scripts/2c-e.R` to redraw the combined layout from the same plotting tables as the individual panels.

The Figure 2 cancer scores average the eligible fold AUCs at their held-out-fold horizons. The TCGA benchmark report in `survival_complete/tcga/results/metrics.csv` pools the same saved out-of-fold risks and scores them at one horizon per cancer.

The train-only Coxnet arm in Supplementary 13 used ComBat within each outer training split and scored each held-out dataset in its original feature coordinates. For each cohort, page 1 uses the same outcome-derived horizon for all arms, with at least ten cases and ten controls.

Supplementary 14 shows external TD-AUC, external Harrell’s C-index, LODO TD-AUC, and LODO Harrell’s C-index in that order. Each difference subtracts the comparator’s score from the pretrained low-rank bilinear Cox score at step 558,000. The comparators are mean and max pooling at the same M1000 checkpoint, a bilinear Cox head on M1000 at pretraining initialization, and a bilinear Cox head on fixed 128-dimensional random gene features. The random-projection arm scales a fixed vector for each gene by its expression, standardized using the training split. The same patients and outcomes enter every comparison. TD-AUC uses the Figure 4 cohort-specific horizons with at least ten cases and ten controls. C-index uses all observed follow-up. Highlighted within-cancer means give each cohort equal weight. The two Lagarde cohorts share a LODO fit and retain individual evaluation rows.

Source prediction checks cover the endpoints, risk direction as supplied to the AUC calculation, fold or cohort membership, matched subjects across arms, support at the selected time horizon, and equal weighting of the applicable test sets. For example, 1a requires ten cases and ten controls, and the 25-cancer panels require five of each. The 25-cancer figures average eligible folds; labels identify cancers with fewer than five. Public checksums bind the output to the data used for the paper. New source data or different numerical library versions can change the rebuilt values and should be investigated before replacing any released file.

## Survival cohort labels

Figures 4b–4e and Supplementary 10–14 use the names METABRIC, SCAN-B, and TCGA. The cancer headings identify the sarcoma and melanoma TCGA cohorts. Other published cohorts use first author and publication year. The two Lagarde cohorts share a source paper and use an accession suffix. The plotting CSVs record the original dataset identifiers in the `cohort` column.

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

The supplied PDFs are the assembly sources for **1c** (bulk expression prediction), **2a** (bilinear head) and **4f** (likelihood-ratio comparison against stage and mismatch-repair status). The assembly crops the unused canvas from the two schematics and enlarges selected labels in its copy of 1c. It places the entire 4f page at its original aspect ratio, 78 mm wide, beside the leave-one-dataset-out comparison. [1c](figures/1c.pdf) · [2a](figures/2a.pdf) · [4f](figures/4f.pdf)

The Figure 4f caption reports the likelihood-ratio statistics supplied in the artwork. Independent recalculation requires the original analysis or an aggregate result table.
