# Replay a 64-dimensional pretraining comparison

This guide covers the registered 64D comparisons. The native arms used 36,000 updates, seed 0, batch size 32 and one A100. For the 128D model selected at step 558,000, use the [FoundationDX pretraining guide](../Pretraining/README.md).

## Check which inputs you have

A fresh checkout with the original probe export and the single-slot replacement ZIP stages **43 of the 48** required files. The verified source mirror supplies the shared ARCHS4 `train.npy` and `val.npy`, the frozen KEGG library, the TCGA annotation workbook and `programs.npz`. With that mirror, both `stage` and `check` verified **48 of 48** and reported `"ready": true`.

| Verified source file | Original path in the mirror |
|---|---|
| Shared normalized ARCHS4 arrays | `fdx_pretraining_study/prepared/train.npy` and `fdx_pretraining_study/prepared/val.npy` |
| Frozen KEGG library from the `fdx_two_probes_with_pathways` export | `enrichr_libraries/KEGG_2021_Human.gmt` |
| TCGA annotation workbook | `fdx_tcga_probes/TCGA.annot.xlsx` |
| Biological program arrays | `fdx_attention_study/biology/prepared/programs.npz` |

The recovered `programs.npz` matches the [scientific protocol](../pretraining_comparisons/training/fdx_pretraining_comparisons/science_protocol.json) SHA-256 `db35cc3a046e33be0290fadca725d7a493f44cde03228796766b859a339d81cb`.

### How this relates to the 128D model

| Source | What it supplies |
|---|---|
| `probe_export_2026-12-01.zip` | Historical probe results, checkpoints, and input manifests. It includes a byte-identical copy of `programs.json` under `fdx_attention_study/biology/export/selected_attention/`. The staging tool checks its hash and installs it at the original training path. |
| `single_slot_replacements.zip` | The curated replacements used with the original probe export. |
| `M1000_128D_best_validation_step_558000_portable.zip` | The selected 128D checkpoint, optimizer state, training code and data manifest. The probe export contains the same step-558,000 training checkpoint. |

The probe export and the 128D portable ZIP record identical SHA-256 hashes for `train.npy` and `val.npy`. Both models use these same normalized ARCHS4 arrays, with 23,064 training profiles and 2,563 validation profiles over 19,205 genes. Get a single verified copy from the original preparation. Neither ZIP includes the arrays. The additional KEGG, biological program and TCGA annotation requirements belong to the 64D replay protocol. [ARCHS4 cohort preparation](../Datasets/README.md#archs4-cancer-subset-for-pretraining)

Request the original probe export, the curated replacement ZIP, and the verified source mirror from the study data custodian. The five mirror inputs listed above are distributed through that authorized route. [Input inventory and access](../probes/provenance/RERUN_INPUTS.md)

## Stage and verify the inputs

Run from the repository root and use an empty work directory outside the checkout. The mirror should keep the original relative paths, including `fdx_pretraining_study/prepared/train.npy` and `fdx_pretraining_study/prepared/val.npy`.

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

Staging restores the original module layout and checks the [export inventory](../probes/provenance/files.csv), the 38 science protocol entries, the launcher sources and the prepared-data receipt. It preserves the protocol’s file hashes when rebasing the historical paths. The original, hash-matched configuration and helper files can come from the mirror or replacement ZIP. Exit status 2 reports unavailable or mismatched inputs. Repeat `stage` on the same work directory after obtaining more files. The earlier training-signature check matched all 66 historical checkpoint receipts for the 11 native arms.

## Run one arm on Slurm

Submit after `check` reports `"ready": true`. The example requests one A100 GPU resource on the source cluster. Adjust the partition and resource selector for your site. The Python environment needs the original CUDA-capable PyTorch stack, NumPy, pandas and PyYAML.

```bash
sbatch --job-name=pretraining-comparisons-replay --partition=gpu --gres=gpu:7g.79gb:1 \
    --ntasks=1 --cpus-per-task=4 --mem=64G --time=04:00:00 \
    --export=ALL,COMPARISONS_PY,COMPARISONS_ENTRY,COMPARISONS_WORK <<'JOB'
#!/bin/bash
set -euo pipefail
exec "$COMPARISONS_PY" -B "$COMPARISONS_ENTRY" train --arm M1000 --work "$COMPARISONS_WORK" --minutes 240
JOB
```

The launcher logs CUDA visibility and requires exactly one visible A100. Resubmit with the same work directory to resume the same arm. Use a new directory for a different arm. The legacy arms B, J and R use their archived checkpoints and historical inventory workflow.
