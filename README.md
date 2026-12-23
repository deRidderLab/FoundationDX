# FoundationDX

This repository accompanies the medRxiv preprint [*Robust cancer outcome prediction across tumor types with bulk gene expression embeddings*](https://www.medrxiv.org/content/10.64898/2026.12.22.26371247v1). FoundationDX learns a representation for each gene in the context of a bulk expression profile. We pretrain the encoder on ARCHS4 profiles, then freeze it and fit a low-rank bilinear head for each prediction task. In the paper, we evaluate mutation status and progression-free survival in TCGA and test how survival models transfer to independent cohorts.

## Run FoundationDX on your own data

The Bring Your Own Data (BYOD) wheel includes the 128-dimensional M1000 encoder, its ordered list of 19,205 genes, and the frozen normalization statistics. The paper uses the checkpoint with the lowest pretraining validation loss, saved at epoch 775 (558,000 updates).

Download `foundationdx_byod-1.0.1-py3-none-any.whl` and `SHA256SUMS` from [FoundationDX BYOD v1.0.1](https://github.com/deRidderLab/FoundationDX/releases/tag/v1.0.1). The wheel includes the evaluation license. Run these commands from the download directory with Python 3.11 or later.

```bash
sha256sum --check SHA256SUMS
python -m pip install ./foundationdx_byod-1.0.1-py3-none-any.whl
foundationdx-byod init my-study
cd my-study
foundationdx-byod run --config config.json --preflight-only
foundationdx-byod run --config config.json
```

Preflight checks gene coverage and the requested cross-validation splits, and estimates how much storage the embeddings will need. The example fits a binary classifier on 20 synthetic samples. Look in `outputs/<run_name>/` for `predictions.csv`, `metrics.csv`, and the fitted head in `deployment/`.

For your own data, provide a CSV or TSV with samples in rows and gene symbols in columns, plus an outcome table with the same sample IDs. In `config.json`, set the two file paths, the task and expression scale, and a new `run_name`. Set `input.allow_low_overlap` to `false` for real data. The example uses just 12 genes to illustrate the format.

BYOD supports binary and multiclass classification, regression, and survival. The guide covers the Jupyter notebook created by `init`, the optional Ensembl mapping, and how to verify the wheel checksum. [BYOD guide](bring_your_own_data/README.md)

## Reproduce the paper

| What you want to inspect | Where to start |
|---|---|
| Paper figures and supplements | [Figure guide](figure_scripts/README.md) and [panel index](figure_scripts/index.csv) |
| Progression-free survival across 25 TCGA cancers and survival in external cohorts | [Paper TD-AUCs](survival_complete/README.md#paper-td-aucs) and [survival benchmark](survival_complete/PAPER_RELEASE.md) |
| Mutation prediction across 100 TCGA tasks | [Mutation benchmark](mutation_tasks/README.md) |
| How representations change during pretraining | [Probe results](probes/README.md) and [pretraining comparisons](pretraining_comparisons/README.md) |
| Supplementary tables | [Model comparisons](pretraining_comparisons/table_S1.md) and [external cohorts](Datasets/table_S2.md) |
| Training setup and checkpoint selection | [FoundationDX pretraining](Pretraining/README.md) |

The checkout includes plotting inputs, reference PDFs for the main figures and [seven combined supplementary figures](figure_scripts/supp_combined/README.md), and aggregate benchmark tables. After setting up the environments for the workflows you want to check, run these commands from the repository root. [Reproduction guide](paper_release/REPRODUCTION.md)

```bash
python -B figure_scripts/paper.py verify --output paper_outputs/figures
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
python -B survival_complete/workflow/benchmark.py verify --current
python -B mutation_tasks/paper.py verify
```

These checks use the files in the checkout. To rerun training or recompute scores from individual predictions, obtain the study inputs and locked folds through the access routes in the data inventory. The verification record describes the supplied artwork and which figures can be rebuilt from their measurements. [Data inventory](Datasets/README.md) · [Verification record](paper_release/VERIFICATION.md)

## Citation and reuse

If you use FoundationDX, please cite the preprint.

> Ahmadreza Iranpour, Carlos Manuel Garcia Fernandez, Lisa de Groot, Dieter Stoker, Joske Ubels and Jeroen de Ridder. [Robust cancer outcome prediction across tumor types with bulk gene expression embeddings](https://www.medrxiv.org/content/10.64898/2026.12.22.26371247v1). *medRxiv*, version 1, 22 December 2026. [doi:10.64898/2026.12.22.26371247](https://doi.org/10.64898/2026.12.22.26371247)

Report the software version and checkpoint you used. For the wheel above, report BYOD v1.0.1 and M1000 128D at epoch 775. [Citation notes](bring_your_own_data/CITATION.md) · [Redistribution notice](bring_your_own_data/REDISTRIBUTION_NOTICE.md)

## License

FoundationDX is available for academic research only under the [Evaluation Software License Agreement](LICENSE.md). Please review the agreement before using the software. [Download the Word version](paper_release/FoundationDx_EULA.docx).
