# FoundationDX representation probes

The paper uses three probes to follow pathway-neighbor enrichment, colon cancer subtype geometry and patient matching during pretraining.

| Experiment | Measurements | Figures |
|---|---|---|
| 128-dimensional M1000 trajectory | 84 checkpoint positions from initialization through 576,000 updates. Stars mark the best validation checkpoint at 558,000 updates (epoch 775). | [Trajectory figure](m1000_trajectory/figures/three_probes_probe2_between_0_to_576000.pdf) · [Measurements and methods](m1000_trajectory/README.md) |
| Controlled pretraining comparisons | Nine axes, including the 64D and 128D M1000 comparison. Each axis uses six matched checkpoint ages through 36,000 updates. | [Nine-page axis comparison](axis_models/three_probe_comparisons/axis_study_three_probes.pdf) · [Plotted values](axis_models/three_probe_comparisons/plotted_values.csv) · [Panel descriptions](axis_models/three_probe_comparisons/README.md) |

From the repository root, redraw both figures with the paper environment.

```bash
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
```

The redraw uses the aggregate measurements included here. It checks the trajectory's plotted numerical layers and compares the rendered image with the reference. The axis redraw checks the frozen table's checksum and its 810 unique measurements. See the [reproduction guide](../paper_release/REPRODUCTION.md) for environment setup and the [input guide](provenance/RERUN_INPUTS.md) for reconstruction from the underlying experiments.
