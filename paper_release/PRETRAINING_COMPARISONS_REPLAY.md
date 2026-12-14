# Replay a 64-dimensional pretraining comparison

We trained the 64-dimensional models for 36,000 updates with seed 0, a batch size of 32 and one A100. The `M1000` model in these [pretraining comparisons](../pretraining_comparisons/README.md) has 64 dimensions. For the 128-dimensional paper model at step 558,000, see [FoundationDX pretraining](../Pretraining/README.md).

## Stage the original module layout

The repository stores these models under `pretraining_comparisons/`. The replay tool restores the original module names in the working directory so the saved protocol and checkpoint checksums remain valid.

Run from the FoundationDX repository root. Choose a new writable scratch directory outside the checkout. The authorized source mirror uses original paths such as `fdx_pretraining_study/prepared/train.npy`. The two ZIP arguments let the tool obtain verified members from the original export and its curated replacements. Omit an input option if the local installation or mirror already supplies those members.

```bash
export COMPARISONS_ENTRY="$PWD/paper_release/pretraining_comparisons_replay.py"
export COMPARISONS_WORK=/path/to/scratch/pretraining_comparisons_64d
export COMPARISONS_PY=/absolute/path/to/pytorch/bin/python
"$COMPARISONS_PY" -B "$COMPARISONS_ENTRY" stage --arm M1000 --work "$COMPARISONS_WORK" \
    --mirror /path/to/authorized-source-mirror \
    --export /path/to/probe_export_2026-12-01.zip \
    --overlay /path/to/single_slot_replacements.zip
"$COMPARISONS_PY" -B "$COMPARISONS_ENTRY" check --arm M1000 --work "$COMPARISONS_WORK"
```

Staging checks the [source inventory](../probes/provenance/files.csv), the [scientific protocol](../pretraining_comparisons/training/fdx_pretraining_comparisons/science_protocol.json) and the prepared-data receipt. The published protocol uses repository-relative names. Its scientific configuration and all 38 member SHA-256 values match the curated study protocol whose original SHA-256 was `1d1ac558ee0f8009aee4a5244e4ef62e8018b91cc69019ca02168e426e805f69`. The inventory preserves the release and original export fingerprints. The historical verifier runs inside the staged directory. Repeating `stage` completes a partial installation. Exit status 2 reports unavailable or mismatched inputs and training requires a successful check.

The protocol pins the single-slot versions of the [comparison configuration](../pretraining_comparisons/training/fdx_pretraining_comparisons/config.json) and `fdx_tcga_probes/registry.json`. These can be supplied from a hydrated study installation or its curated overlay. Two method documents and the shared `fdx_attention_study/common.py` and `fdx_probes/common.py` helpers require the original, hash-matched versions. The release copies of the shared helpers use the active interpreter and, when invoked for GPFS quota reporting, the current user and `M1000_GPFS_FILESYSTEM`. The training entry point uses its own study-directory storage check.

Verification with the public checkout, authorized study inputs and the original export reproduced **42 of 48** required files. Six inputs still require an authorized source.

| Missing relative path | Role |
|---|---|
| `fdx_pretraining_study/prepared/train.npy` and `val.npy` in the same directory | Training and validation expression matrices |
| `enrichr_libraries/KEGG_2021_Human.gmt` | Frozen pathway annotation |
| `fdx_attention_study/biology/prepared/programs.json` and `programs.npz` in the same directory | Frozen biological program definitions and arrays |
| `fdx_tcga_probes/TCGA.annot.xlsx` | Frozen TCGA annotation workbook |

The trainer verifies the entire science protocol, including the annotation files, before its first update. The stage and check commands independently identified the same six missing inputs. The training-signature digests computed from the staged source matched all 66 historical checkpoint receipts for the 11 native arms at six steps. Training requires all 48 verified inputs.

## Run one arm on Slurm

After `check` reports `"ready": true`, use the same exported variables and the following submission in an authorized environment. The example requests one full A100 MIG device on the local GPU partition. Use your site's equivalent A100 resource selector elsewhere. The selected Python environment needs the original CUDA-capable PyTorch stack, NumPy, pandas and PyYAML.

```bash
sbatch --job-name=pretraining-comparisons-replay --partition=gpu --gres=gpu:7g.79gb:1 \
    --ntasks=1 --cpus-per-task=4 --mem=64G --time=04:00:00 \
    --export=ALL,COMPARISONS_PY,COMPARISONS_ENTRY,COMPARISONS_WORK <<'JOB'
#!/bin/bash
set -euo pipefail
exec "$COMPARISONS_PY" -B "$COMPARISONS_ENTRY" train --arm M1000 --work "$COMPARISONS_WORK" --minutes 240
JOB
```

The launcher logs Slurm’s CUDA visibility, checks that one A100 is visible and runs the original training module in the staged directory. Resubmit the same job to resume from its verified recovery state. Use a fresh working directory for a different model. The legacy models B, J and R require their historical checkpoints and original inventory workflow.
