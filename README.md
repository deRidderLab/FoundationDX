# FoundationDX paper repository

FoundationDX is a bulk-transcriptome foundation model. The paper checkpoint is the 128-dimensional, single-slot model at **epoch 775 (558,000 optimizer updates)**, selected by minimum full-validation pretraining loss. The low-rank bilinear head is a downstream model fitted for each task. Commands below start at the repository root.

| Goal | Start here |
|---|---|
| Redraw the paper | [Panel index](figure_scripts/index.csv), [figure instructions](figure_scripts/README.md), [selected probe figures](paper_release/REPRODUCTION.md#selected-probe-figures) |
| Use your own data | [Epoch-775 quickstart](bring_your_own_data/README.md) and [notebook](bring_your_own_data/notebooks/BYOD_quickstart.ipynb) |
| Reproduce an analysis | [Assets, access and environments](paper_release/REPRODUCTION.md), [survival](survival_complete/PAPER_RELEASE.md), [mutation](mutation_tasks/README.md), [pretraining comparisons](axis_study/README.md) |
| Prepare a public release | [Local handoff, licensing and citation](paper_release/PUBLICATION.md) |

## Redraw the paper figures

The clone contains plotting scripts, final PDFs and the reviewed inputs for 16 numbered panels, thirteen supplements and two probe figures. Figure 3c uses group summaries and an anonymized artwork layer for individual tumor trajectories. Use the figure preparation command with authorized measurements to rebuild that layer. The A4 assemblies for Figures 1, 2 and 4 include the supplied artwork for panels 1c, 2a and 4f and have separate Markdown captions. [Final A4 figures and captions](figure_scripts/README.md#final-a4-figures)

```bash
python -B figure_scripts/paper.py list
python -B figure_scripts/paper.py verify --output paper_outputs/figures
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
```

## Run FoundationDX on your own data

The FoundationDX BYOD wheel includes the frozen epoch-775 encoder and its 19,205-gene input definition. After downloading the wheel, install it in a Python 3.11+ environment and run the synthetic example.

```bash
python -m pip install ./foundationdx_byod-1.0.0-py3-none-any.whl
foundationdx-byod init my-study
cd my-study
foundationdx-byod run --config config.json --preflight-only
foundationdx-byod run --config config.json
```

The quickstart covers input formats, the notebook and running directly from a clone. [BYOD instructions](bring_your_own_data/README.md)

## Verify published benchmark tables

```bash
python -B survival_complete/workflow/benchmark.py verify --current
python -B mutation_tasks/paper.py verify
```

These commands check the Git-distributed results. The study instructions describe the additional checks on individual predictions, folds and model inputs once those assets have been restored. Follow the [reproduction guide](paper_release/REPRODUCTION.md) for asset names, checksums and access routes.
