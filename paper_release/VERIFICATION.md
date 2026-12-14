# FoundationDX release verification

The public candidate packages the epoch-775 inference model, paper figures and benchmark aggregates. The [machine-readable verification results](verification.json) record their identities and the checks for each panel.

| Component | Check and result |
|---|---|
| BYOD | The checkout contains 13 inference files. The 16.99 MiB checkpoint matches all 126 learned tensors in the original step-558,000 training state, including all 4,440,833 values. Comparing encoded outputs on two synthetic 19,205-gene profiles gave a maximum absolute difference of 0.0. CLI preflight and 29 CPU tests passed. The default CLI completed five outer folds and scored each of the 20 synthetic samples once. The saved deployment was reloaded and scored all 20 profiles with the bundled encoder. The unmodified notebook passed offline preflight in an in-process Jupyter kernel. The separate notebook-kernel launcher terminated during startup in the validation environment. |
| Paper figures | All 33 indexed PDFs and 55 unique plotting inputs passed checksum verification. The 27 quantitative panels and three layouts passed page, text and raster checks at 110 dpi. The A4 Figures 1, 2 and 4 matched the reference pixels exactly. The three supplied panels matched their reference PDFs byte for byte. |
| TCGA survival | The fold scores and cancer-level means for Figure 2c rebuilt byte for byte from the standard 25-cancer held-out predictions. The axis settings match the current M1000 paper layout. Per model, 118 of 125 scheduled folds contributed an estimable TD-AUC. The four comparator columns share those eligible folds. The expanded SKCM bilinear mean was 0.6072415993755399. |
| Probes | All 84 trajectory positions and 810 pretraining comparison measurements spanning 15 model arms were checked. The trajectory PDF and PNG and the nine-page comparison PDF were reproduced byte for byte. |
| Survival benchmark | The public verifier checked seven views, 1,349 metric cells and support for 1,829 fits. The 236-file results receipt rebuilt byte for byte. The authorized evaluation checked all 344,439 held-out predictions against patient, fold, endpoint and outcome records. SKCM used 454 participants and 322 PFS events. The five job schedules passed dry-run checks. |
| Mutation benchmark | The frozen five-fold benchmark covers 100 tasks across 16 cohorts and 11 methods. All 5,500 fold metrics and 1,100 task means passed aggregate verification. The historical authorized replay checked AUROC and trapezoidal AUPRC on 496,738 held-out predictions. |

## Source and access limits

- Panels 1a and 2a are supplied schematics used in the A4 assemblies. Panel 4f is supplied artwork. Regenerating the schematics requires their editable sources. Recalculating the statistics in 4f requires the underlying results. [Assembly sources](../figure_scripts/README.md#supplied-artwork)
- The trajectory export contains weights for 10 of 84 measured checkpoint positions. Its saved measurements support the complete published redraw. Fresh 64D training requires the normalized training and validation matrices and four additional frozen reference files. [Required inputs](../probes/provenance/RERUN_INPUTS.md) · [Pretraining comparisons replay guide](PRETRAINING_COMPARISONS_REPLAY.md)
- Complete training and rehashing every survival head were outside the release checks. Individual outcomes, predictions and locked folds use authorized access routes. [Benchmark inventory](../Datasets/asset_inventory.csv)
- The laboratory must approve distribution terms for the code, weights, third-party material and supplied artwork, and finalize the citation before public release. [Publication handoff](PUBLICATION.md)
