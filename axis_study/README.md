# Controlled pretraining comparisons

The core study compares fourteen 64-dimensional single-slot encoder variants at 0, 1,800, 3,600, 7,200, 18,000 and 36,000 optimizer updates using training seed 0. Fifteen registered comparisons cover eight pretraining axes. The ninth axis compares 64D and 128D M1000 at the same six ages. Patient-bootstrap intervals quantify variation across patients within a run.

The [nine-page comparison PDF](../probes/axis_models/three_probe_comparisons/axis_study_three_probes.pdf) overlays models for each axis. The [figure guide](../probes/axis_models/three_probe_comparisons/README.md) lists the paired arms, panel definitions and input measurements. The [long-run 128D trajectory](../probes/m1000_trajectory/README.md) follows the paper model through 576,000 optimizer updates.

| Material | Location |
|---|---|
| Registered arms and pairs | [Study configuration](training/fdx_axis_study/config.json) |
| Training implementation and scientific protocol | [Training program](training/fdx_axis_study/train.py) · [Model definitions](training/fdx_axis_study/models.py) · [Frozen protocol](training/fdx_axis_study/science_protocol.json) |
| Weights for all 84 arm–checkpoint positions | [Checkpoint registry](checkpoints/registry.csv) · [Study asset manifest](../paper_release/study_assets.json) |
| Training from the verified original inputs | [Axis replay instructions](../paper_release/AXIS_REPLAY.md) |
