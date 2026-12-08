# M1000 128D — 558,000-step best-validation portable export

This is the actual **M1000_128d, step 558,000 (epoch 775), training seed 0** model. The package is self-contained and uses relative paths. Copy the whole extracted folder to the other HPC; no original repository, source dataset or source-cluster account is required.

| Setting | Value |
|---|---|
| Input | 19,205 genes, ordered by `metadata/gene_names.txt` |
| Contextual gene embeddings | `[samples, 19205, 128]` |
| Native patient/sample representation | `[samples, 128]` from one learned PMA slot |
| Encoder | Shared Set Transformer, four ISAB blocks, 128 inducing points, four attention heads |
| Pretraining views | 1,000 context genes and eight 1,000-gene target views |
| PMA slots | **One** — eight target views do not mean eight PMA slots |
| Parameters | 4,440,833 |
| Checkpoint | `checkpoints/M1000_128D_step_558000.pt` |

All pretrained encoder, PMA, projector and reconstruction-decoder weights are preserved exactly. The default loader uses the validation-selected 558k model. Its full original training state is provided under `training/checkpoints/step_558000.pt`, with AdamW, RNG, sample/view order and validation history preserved. The compact and full checkpoint contain the same learned weights. Fit downstream classifiers using your own task labels. Expression datasets and task-specific classifier weights are not included.

## Install and verify

The tested environment is Python 3.11.14, PyTorch 2.6.0, NumPy 2.3.5 and pandas 2.3.3. On the destination HPC, install a PyTorch 2.6.0 build appropriate for its CUDA/GPU setup, then install the requirements. CPU inference is also supported.

```bash
cd M1000_128D_best_validation_step_558000
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B smoke_test.py
```

The smoke test uses synthetic expression only. It verifies file hashes, the actual 128D checkpoint, normalization and gene ordering, PMA features, contextual tokens, projector and decoder outputs against a reference generated from the original checkpoint. It does not train the encoder. Small numerical differences can occur across software versions or hardware; the test reports its maximum differences.

## Encode a CSV on the new HPC

The expression file must have **samples as rows and genes as columns**. Supply TPM values, natural-log `log1p(TPM)` values, or values already standardized with these exact pretraining statistics. Select the input scale explicitly so log1p/normalization is not applied twice.

```bash
python -B extract_embeddings.py \
  --expression /path/to/expression.csv \
  --sample-column patient_id \
  --gene-format symbols \
  --input-scale log1p \
  --device cuda \
  --batch-size 4 \
  --output-dir /path/to/features_128d_558000
```

For untransformed TPM use `--input-scale tpm`. For already standardized model inputs use `--input-scale standardized`. For Ensembl IDs use `--gene-format ensembl`; version suffixes are removed and the exact original Ensembl-to-model-gene mapping in `metadata/genes.csv` is used. Gene symbols must match the supplied names; aliases are not inferred.

The extractor reorders gene columns, ignores extra columns and rejects missing genes, duplicates, nonfinite values and invalid scales. It never fits new normalization statistics. The output directory must be empty. Sample IDs and row order are preserved; select the first expression row per patient upstream if following the study's cohort rule.

Outputs:

- `pooled_pma.npy`: FP32 `[number_of_samples, 128]`, directly usable by a downstream classifier.
- `samples.csv`: the corresponding sample IDs in feature-row order.
- `gene_names.txt`: the model gene order.
- `metadata.json`: checkpoint identity, input scale, normalization and output shapes.

Add `--save-tokens` to also write full contextual gene embeddings in per-batch NumPy files under `tokens/`. These have shape `[batch, 19205, 128]`; the metadata gives each shard's global row range. Full FP32 tokens require about 9.8 MB per sample. `--token-dtype float16` reduces storage size while inference remains FP32.

## Use the model directly in Python

Run from this package directory, or add its absolute path to `sys.path` in your downstream project.

```python
import pandas as pd
from downstream import load_model, prepare_expression, iter_embeddings

model = load_model(device="cuda")  # eval mode, all model weights frozen
expression = pd.read_csv("expression.csv", index_col="patient_id")
x = prepare_expression(expression, input_scale="log1p", gene_format="symbols")

for batch in iter_embeddings(model, x, batch_size=4, return_tokens=True):
    pooled = batch["pooled"]  # NumPy float32: [batch, 128]
    tokens = batch["tokens"]  # NumPy float32: [batch, 19205, 128]
    # Fit/evaluate your downstream head using the matching sample rows.
```

These are the raw pretrained PMA features used by the study's PMA downstream readout. They are distinct from the mean of contextual tokens and from projected JEPA vectors.

For a custom PyTorch training loop:

```python
import torch
from downstream import load_model

model = load_model(device="cuda", frozen=False)
model.train()  # enable this only when intentionally fine-tuning the encoder
# x: torch.float32 [batch, 19205], already in the supplied order and normalization
tokens = model.backbone.encode_tokens(x)
pooled = model.backbone.global_encoder.pma(tokens)[:, 0, :]
# Attach your own supervised head; the full pretrained model is available.
```

Contextual gene embeddings require a forward pass with the sample's expression. The static gene-embedding lookup table alone is not the contextual representation. The encoder supports smaller measured gene sets through its explicit gene-index interface, but changing the visible gene context changes the representation; use the full supplied gene set to match the reported downstream evaluation.

## Optional Slurm example

Edit `run_extract.slurm` for the destination HPC's account/partition and Python environment. Submit from this package directory:

```bash
sbatch run_extract.slurm \
  --expression /path/to/expression.csv \
  --sample-column patient_id --gene-format symbols --input-scale log1p \
  --device cuda --output-dir /path/to/features_128d_558000
```

## Provenance

`PROVENANCE.json` identifies the source checkpoint and unchanged architecture files. `EXPORT_MANIFEST.json` lists package file hashes. The compact inference checkpoint preserves every learned tensor exactly; the full training checkpoint is copied byte for byte from the original 558k file. Normalization and gene-order metadata are copied from the original pretraining preparation. No patient-level expression or labels are bundled.

## Resume pretraining on another GPU cluster

The original normalized training arrays are not in this archive. For exact continuation, transfer `train.npy` and `val.npy` from the original preparation into a data directory. Their SHA-256 values and shapes are in `training/data_manifest.json`; the trainer verifies them before restoring state. Normalization, architecture and learning rate remain unchanged.

```bash
CUDA_VISIBLE_DEVICES=0 python -B train.py --data /path/to/prepared_data --output /path/to/new_run --steps 702000
```

The example absolute target 702k adds 200 epochs to this 558k model. Choose your own absolute epoch-boundary target with the required `--steps` argument; exporting does not start training. The trainer restores the full state, validates every epoch (720 steps), saves regular checkpoints every 7,200 steps and each new validation minimum, and retains the inherited best model. There is no patience counter. Rerun the same command to resume from its verified latest/previous recovery file after a time limit. It yields before its four-hour allocation ends. `run_train.slurm` is an editable destination-cluster example.

Exact resume requires one visible CUDA GPU and the same prepared pretraining data. For downstream fine-tuning on a different cohort, use `load_model(frozen=False)` and your own training loop as shown above. CPU inference is supported. `python -B training_smoke.py` performs a disposable two-profile CPU update against a source-generated reference; only that synthetic test copy omits the GPU RNG entry. The archived GPU state is unchanged.

## Validation selection

This model achieved the minimum full-validation combined loss of **0.5328174277390069**, at **558,000 updates / epoch 775**, among all recorded validation checkpoints through **576,000 updates**. The comparison uses the same 2,563 validation profiles; earlier checkpoints win exact ties. This is selection by pretraining validation loss, not by a downstream task. `metadata/selection.json` records the selection and source checksum. `metadata/validation_history.csv` contains the aggregate validation history without expression profiles or patient identifiers.
