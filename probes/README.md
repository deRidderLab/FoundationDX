# FoundationDX representation probes

We used two probes to track what FoundationDX learns about genes and patients during pretraining.

## Paper figures

| Figure | What it shows |
|---|---|
| [128D M1000 trajectory](m1000_trajectory/figures/two_probes_0_to_576000.pdf) | The two probes at 84 checkpoints from initialization through 576,000 updates. Stars mark the best validation checkpoint at 558,000 updates (epoch 775). [Measurements and methods](m1000_trajectory/README.md) |
| [Nine pretraining comparisons](pretraining_comparisons/two_probe_comparisons/pretraining_comparisons_two_probes.pdf#page=2) | Matched checkpoints through 36,000 updates, including M1000 at 64 and 128 dimensions. [Panel descriptions](pretraining_comparisons/two_probe_comparisons/README.md) · [Plotted values](pretraining_comparisons/two_probe_comparisons/plotted_values.csv) |

| Probe | Measurement |
|---|---|
| 1 · Pathway neighbors | Reactome and KEGG pathway matches above chance among each gene's 20 nearest neighbors. |
| 2 · Patient matching | Matching energy for the same patient, another patient of the same cancer, and other cancers, plus the differences between those conditions. |

For the related gene-neighborhood panels and supplementary plots, see the [paper figure guide](../figure_scripts/README.md).

## Redraw from saved measurements

From the repository root, install the figure requirements in a Python 3.11 environment and redraw the ten-page source PDF.

```bash
python -m pip install -r paper_release/requirements-figures.txt
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
```

The redraw uses the aggregate measurements in Git. It checks the trajectory's plotted values and compares the rendered PNG with the reference. The comparison redraw verifies the table checksum and all 630 measurements. [Reproduction guide](../paper_release/REPRODUCTION.md#selected-probe-figures)

## Rerun a probe or training comparison

Rerunning probes from expression requires the original cohort inputs and the corresponding checkpoints. The 64D training replay has its own verified input set. [Scoring workflow](scoring/README.md) · [Probe input guide](provenance/RERUN_INPUTS.md) · [64D pretraining replay](../paper_release/PRETRAINING_COMPARISONS_REPLAY.md)
