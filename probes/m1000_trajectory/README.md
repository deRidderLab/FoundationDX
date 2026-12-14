# M1000 128D pretraining trajectory

The six panels follow three probes at 84 checkpoint positions from initialization through 576,000 optimizer updates for training seed 0. Stars mark the checkpoint with the lowest pretraining validation loss at step 558,000 (epoch 775). [PDF](figures/three_probes_probe2_between_0_to_576000.pdf) · [PNG](figures/three_probes_probe2_between_0_to_576000.png)

| Panels | Measurement |
|---|---|
| A and B | Reactome and KEGG pathway-neighbor matches above analytic chance among the top 20 neighbors. |
| C and D | Mean between-subtype cosine distance across the six equally weighted CMS subtype pairs among 370 TCGA COAD patients. C uses full contextual gene tokens and D uses the native 128D pooled representation. |
| E and F | E shows matching energy for the same patient, another patient of the same cancer, and a patient of another cancer. F shows the same-cancer energy minus self energy, and the other-cancer energy minus same-cancer energy. |

The pathway and matching evaluations use 32 patients in each of 33 TCGA cancers. Intervals in panels A–D are pointwise 95% patient-bootstrap intervals. The paper’s patient-matching probe (Probe 3) is labeled Probe 4 in the original measurements.

The GitHub checkout includes the observed series and plot fixture. The redraw checks the plotted values against that fixture and compares the rendered PNG with the released image. [Aggregate measurements](results/exports/576k/results.json) · [Redraw command](../README.md#redraw-from-saved-measurements)

The checkpoint registry identifies all 84 evaluated positions by hash. Weights for ten of those positions are available in the separate trajectory archive. Rescoring from expression also requires the original cohort inputs. [Checkpoint registry](checkpoints/registry.csv) · [Rerun inputs](../provenance/RERUN_INPUTS.md)
