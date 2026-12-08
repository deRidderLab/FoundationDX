# M1000 128D pretraining trajectory

The six panels follow 84 evaluated checkpoint positions through 576,000 optimizer updates for training seed 0. Stars mark the minimum validation loss at step 558,000 (epoch 775). [PDF](figures/three_probes_probe2_between_0_to_576000.pdf) · [PNG](figures/three_probes_probe2_between_0_to_576000.png)

| Panels | Measurement |
|---|---|
| A and B | Reactome and KEGG pathway-neighbor matches above analytic chance among the top 20 neighbors. |
| C and D | Mean between-subtype cosine distance across the six equally weighted CMS subtype pairs among 370 TCGA COAD patients. C uses full contextual gene tokens and D uses the native 128D pooled representation. |
| E and F | Matching energy for the same patient, another patient of the same cancer, and other cancers. F shows the differences between adjacent conditions. |

The pathway and matching evaluations use 32 patients in each of 33 TCGA cancers. Intervals in panels A–D are pointwise 95% patient-bootstrap intervals. Panel labels in the original measurements use Probe 4 for patient matching. It is Probe 3 in the paper.

The [aggregate measurements](results/exports/576k/results.json) contain the observed series. The [checkpoint registry](checkpoints/registry.csv) lists every evaluated position with its checkpoint hash and whether the study export included those weights. The prepared study bundle contains weights for ten of the 84 positions. The [redraw script](code/three_probe_summary.py) checks numerical plot layers against a frozen fixture before applying the six-panel paper layout. See the [probe guide](../README.md) for the redraw command.
