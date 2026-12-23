# FoundationDX pretraining

We pretrained FoundationDX on bulk RNA-seq profiles from the [ARCHS4 v2.5 cancer subset](../Datasets/README.md#archs4-cancer-subset-for-pretraining). The model learns a 128-dimensional representation of each gene in the context of the other genes in a sample. For the paper’s bilinear analyses, we froze the encoder and fitted a separate low-rank bilinear head for each prediction task.

**To use FoundationDX on your own data**, download the wheel from [release v1.0.1](https://github.com/deRidderLab/FoundationDX/releases/tag/v1.0.1) and follow the [BYOD quickstart](../bring_your_own_data/README.md#install-and-run-the-example). The wheel includes the epoch-775 encoder, gene order and normalization statistics. You can skip the training setup below.

## How we trained the encoder

For each profile, we sampled 1,000 context genes and eight sets of 1,000 target genes. Each target set excluded the context genes. Different target sets could overlap.

A shared [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) encodes all nine sets. It adds a learned gene embedding to a projection of the gene’s expression value, then updates each gene representation through four attention blocks. Pooling by multihead attention (PMA) produces one 128-dimensional vector per set.

The decoder predicts target expression from the context vector and context expression from each target vector. We also trained the projected vectors from the same profile to stay close to their mean and applied [SIGReg](https://arxiv.org/abs/2511.08544) across profiles to discourage collapse. The [loss implementation](M1000_128D_best_validation_step_558000/m1000/model.py) and [configuration](M1000_128D_best_validation_step_558000/config.json) give the exact calculation.

| Setting | Value |
| --- | --- |
| ARCHS4 profiles | 23,064 training and 2,563 validation |
| Input | 19,205 genes, standardized per gene after `log1p(TPM)` using training statistics |
| Encoder | 4 induced set attention blocks, 4 heads, 128 inducing points, 0.1 dropout |
| Loss weights | 1.0 reconstruction, 0.95 alignment, 0.05 SIGReg |
| Optimizer | AdamW with learning rate 0.0001 and weight decay 0.0001 |
| Training | Batch size 32, seed 0, FP32, gradient norm clipped at 1.0 |
| Duration | 800 epochs, 720 updates per epoch, 576,000 updates in total |

## Checkpoint selection

We selected **epoch 775 (558,000 updates)** because it had the lowest combined loss on the full pretraining validation set (0.532817). Downstream outcomes played no role in this choice. The [validation history](M1000_128D_best_validation_step_558000/metadata/validation_history.csv) contains the loss components at each evaluation. The [selection record](M1000_128D_best_validation_step_558000/metadata/selection.json) identifies the checkpoint and its SHA-256 checksum.

## Models and baselines

We used the name M1000 for FoundationDX during training. For BulkFormer and BulkRNABERT weights, see the original repositories linked below.

| Directory | What it contains |
| --- | --- |
| [M1000_128D_best_validation_step_558000](M1000_128D_best_validation_step_558000/) | Encoder, training and extraction code, configuration and validation history for the selected model. For the weights and smoke-test files used by these scripts, follow the restoration steps below. |
| [M1000_128D_epoch0_reconstructed](M1000_128D_epoch0_reconstructed/provenance.json) | Record of how we reconstructed the untrained, seed-0 comparator. The [configuration in the selected model’s directory](M1000_128D_best_validation_step_558000/config.json) has the same SHA-256 checksum as the original configuration listed in this record. |
| [autoencoders](autoencoders/model_code/AE_model.py) | Our ARCHS4 masked autoencoder baseline with a 1,028-dimensional latent representation. |
| [bulkformer](bulkformer/) | BulkFormer extraction code. [Kang et al. (2026)](https://doi.org/10.1016/j.cels.2026.101657) · [Original repository](https://github.com/KangBoming/BulkFormer) · [License](bulkformer/LICENSE) |
| [bulkrnabert](bulkrnabert/) | BulkRNABERT extraction code. [Gélard et al. (2025)](https://proceedings.mlr.press/v259/gelard25a.html) · [Original repository](https://github.com/instadeepai/multiomics-open-research) · [License](bulkrnabert/LICENSE.md) |

## Restoring the training files

The README inside the checkpoint directory is part of the original portable export and describes that complete archive. In a GitHub checkout, the inference checkpoint, gene order, and preprocessing statistics are bundled under BYOD. **Restore the portable export before running its own smoke tests, feature extractor, or training script.** For the installable workflow on your own data, use the BYOD package. [Original export instructions](M1000_128D_best_validation_step_558000/README.md) · [BYOD quickstart](../bring_your_own_data/README.md#install-and-run-the-example)

Obtain `m1000-epoch775-inference.zip`, `m1000-epoch775-training.pt` and `pretraining-support.zip` from the study’s authorized mirror. The [reproduction guide](../paper_release/REPRODUCTION.md#research-assets) lists the contents of each file. Place all three in one directory and run this command from the repository root.

```bash
python -B paper_release/study_assets.py restore-pretraining --assets-dir /path/to/assets --destination .
```

The [training script](M1000_128D_best_validation_step_558000/train.py) resumes from epoch 775. It requires one visible CUDA GPU and the original normalized ARCHS4 matrices, `train.npy` and `val.npy`, supplied separately. It checks both files against the restored data manifest before training.
