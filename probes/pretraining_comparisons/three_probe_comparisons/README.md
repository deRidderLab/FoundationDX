# Pretraining comparisons across three probes

[Open the nine-page figure PDF](pretraining_comparisons_three_probes.pdf) · [Plotted values](plotted_values.csv) · [Redraw script](plot.py)

Each page overlays the models for one pretraining axis on a shared set of six panels. The nine axes cover 16 registered pairwise comparisons and 15 distinct models, each with a single PMA slot. All pages use seed 0 at 0, 1,800, 3,600, 7,200, 18,000 and 36,000 optimizer updates. Models used in several comparisons appear once in the data table, which contains 810 measurements across 90 model/checkpoint positions.

| Panels | Measurement and source |
|---|---|
| A and B · Probe 1 | Reactome and KEGG pathway-neighbor matches above analytic chance among the top 20, aggregated across 32 patients in each of 33 TCGA cancers. |
| C and D · Probe 2 | Raw mean between-CMS cosine distance, with the six subtype-pair means weighted equally, in 370 TCGA COAD patients. C uses full contextual gene tokens. D uses each model’s native PMA slot at 64 or 128 dimensions. A–D show the saved pointwise 95% patient-bootstrap intervals. |
| E and F · Probe 3 | E shows matching energy for the same patient, another patient of the same cancer, and a patient of another cancer. F shows the same-cancer energy minus self energy, and the other-cancer energy minus same-cancer energy. The calculation weights the 33 cancers equally. |

The legend identifies the models on each page. When an axis has several disjoint pairs, each pair has one color and its two models use different line styles and markers. The plots within each panel share a vertical scale. The original measurements call patient matching Probe 4. Raw matching energy depends on the training objective and its scale, so interpret it within the objective listed for each model.

Page 9 compares M1000 at 64D and 128D. The registered configurations differ only in embedding width. The 64D arm is the M1000 model also shown on page 5. The 128D pathway and energy scores come from the width study, and its raw between-CMS distances come from the trajectory export for the same checkpoints. All six checkpoints have measurements at both widths.

| PDF page | Axis | Compared models |
|---|---|---|
| 1 | Loss | B vs R, B vs J |
| 2 | View size | B vs S250 |
| 3 | View geometry | B vs S70D |
| 4 | Context and target overlap | S70D vs S70O |
| 5 | Number of target views | B vs M1000, S250 vs M250, S70O vs M70, P70 vs P70-8, D70 vs D70-8 |
| 6 | Number of encoders | P70 vs D70, P70-8 vs D70-8 |
| 7 | JEPA alignment | S70O vs P70, M70 vs P70-8 |
| 8 | Expression decoder | B vs Q1 |
| 9 | M1000 embedding width | M1000 64D vs M1000 128D |

Redraw the nine-page PDF from the plotted values in GitHub. To reconstruct and verify that table, restore `probe-aggregate-sources.zip`, which contains the nine original aggregate inputs. [Redraw command](../../README.md#redraw-from-saved-measurements) · [Rerun inputs](../../provenance/RERUN_INPUTS.md)
