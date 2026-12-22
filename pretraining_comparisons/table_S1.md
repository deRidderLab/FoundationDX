**Table S1. Pretraining model configurations and matched comparisons.**

The table lists 14 configurations with 64-dimensional (64D) embeddings and the 128D FoundationDX encoder (fig. S1). Figure S2A shows ten contrasts at 36,000 optimizer updates. Figure S2B compares the pretraining objectives for models B, R and J at initialization and after 1,800, 3,600, 7,200, 18,000 and 36,000 updates. Parameter counts cover the full pretraining models, including any registered pretraining heads and both backbones for the separate-encoder configurations.

| Model | Token width | Loss | JEPA alignment | Encoders | Genes per context / target | Targets per context | Context–target sampling | Expression decoder | Parameters | Matched difference |
| --- | ---: | --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| B | 64 | Combined | Centroid | Shared | 1,000 / 1,000 | 1 | Disjoint | MLP | 1,745,281 | Reference |
| R | 64 | Reconstruction only | None | Shared | 1,000 / 1,000 | 1 | Disjoint | MLP | 1,745,281 | Reconstruction only vs B |
| J | 64 | JEPA only | Centroid | Shared | 1,000 / 1,000 | 1 | Disjoint | None | 1,728,640 | JEPA only vs B |
| S250 | 64 | Combined | Centroid | Shared | 250 / 250 | 1 | Disjoint | MLP | 1,745,281 | Smaller views vs B |
| S70D | 64 | Combined | Centroid | Shared | 13,443 / 5,762 | 1 | Disjoint | MLP | 1,745,281 | Disjoint 70/30 split vs B |
| S70O | 64 | Combined | Centroid | Shared | 13,443 / 5,762 | 1 | Independent | MLP | 1,745,281 | Independent sampling vs S70D |
| FoundationDX encoder | 64 | Combined | Centroid | Shared | 1,000 / 1,000 | 8 | Disjoint | MLP | 1,745,281 | Eight targets vs B |
| M250 | 64 | Combined | Centroid | Shared | 250 / 250 | 8 | Disjoint | MLP | 1,745,281 | Eight targets vs S250 |
| M70 | 64 | Combined | Centroid | Shared | 13,443 / 5,762 | 8 | Independent | MLP | 1,745,281 | Eight targets vs S70O |
| P70 | 64 | Combined | Predictor | Shared | 13,443 / 5,762 | 1 | Independent | MLP | 1,761,985 | Predictor vs S70O |
| P70-8 | 64 | Combined | Predictor | Shared | 13,443 / 5,762 | 8 | Independent | MLP | 1,761,985 | Eight targets vs P70, predictor vs M70 |
| D70 | 64 | Combined | Predictor | Separate | 13,443 / 5,762 | 1 | Independent | MLP | 3,474,049 | Separate encoders vs P70 |
| D70-8 | 64 | Combined | Predictor | Separate | 13,443 / 5,762 | 8 | Independent | MLP | 3,474,049 | Eight targets vs D70, separate encoders vs P70-8 |
| Q1 | 64 | Combined | Centroid | Shared | 1,000 / 1,000 | 1 | Disjoint | Gene-query attention + MLP | 1,761,921 | Gene-query attention vs B |
| FoundationDX encoder | 128 | Combined | Centroid | Shared | 1,000 / 1,000 | 8 | Disjoint | MLP | 4,440,833 | 128D vs 64D encoder |

All configurations used the same ARCHS4 v2.5 cancer RNA-seq split (23,064 training and 2,563 validation profiles). Expression in transcripts per million (TPM) was transformed as log(1 + TPM). Each of the 19,205 genes was standardized using its training-set mean and standard deviation. Each encoder used four induced set attention blocks, four attention heads, 128 inducing points, dropout of 0.1, and one pooling by multihead attention (PMA) slot per view. Training used seed 0, batches of 32 profiles, AdamW with a learning rate and weight decay of 0.0001, 32-bit floating-point precision, and gradient norm clipping at 1.

The combined loss weights bidirectional expression reconstruction by 1.0, latent alignment by 0.95, and sketched isotropic Gaussian regularization (SIGReg) by 0.05. The reconstruction-only loss uses expression mean squared error. The joint embedding predictive architecture (JEPA) loss uses alignment and SIGReg. Centroid alignment brings projected views of each profile toward their mean and applies SIGReg to the projected views. Predictor alignment maps the pooled context representation to the pooled targets and regularizes the context, prediction, and targets.

A view is a set of genes from one expression profile. Disjoint targets exclude the context genes, and the 70/30 disjoint setting partitions all 19,205 genes. Independent sampling permits overlap between context and target. Multiple targets can overlap with one another. View size and target count affect the number of genes encoded per optimizer update. Separate encoders start with identical weights and each receives gradients from the joint loss. The multilayer perceptron (MLP) decoder receives a pooled representation and a gene embedding. Q1 queries the single PMA slot with the embeddings of the genes being reconstructed before applying the MLP.

The 64D and 128D encoder rows correspond to run IDs `M1000` and `M1000_128d`. Both width-study runs reached 72,000 updates. The 128D run continued to 576,000 updates. The paper checkpoint at 558,000 updates (epoch 775) had the lowest combined loss on the full pretraining validation set.

[Training configurations](training/fdx_pretraining_comparisons/config.json) · [Core checkpoint registry](checkpoints/registry.csv) · [Full comparison plots, pages 2–10](../figure_scripts/figures/supp1.pdf#page=2) · [128D model record](../Pretraining/M1000_128D_best_validation_step_558000/MODEL_INFO.json) · [Machine-readable table](table_S1.csv)
