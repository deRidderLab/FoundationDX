# Score the retained probes

`../score.py` scores the installed 128D trajectory or 64D comparison checkpoints. The defaults are pathway neighbors (Probe 1) and native patient matching (Probe 2). Select `pathway_recovery` or `patient_retrieval` with `--probe` for the separate analyses. Patient retrieval is available on the 64D comparison models.

The worker loads each full frozen model and uses the original numerical kernels, patient order, gene order, sets, masks, and bootstrap strata. Pathway uncertainty uses the pan-cancer bootstrap. Matching averages native energies over five paired masks, then averages patients within each cancer and weights cancers equally. The saved matching arrays also retain the native loss components and the per-reference cancer means.

## Preflight and run

Run from the repository root in an environment with PyTorch. Rescoring requires the [authorized source installation, input matrices and checkpoints](../provenance/RERUN_INPUTS.md). The [public redraw](../README.md#redraw-from-saved-measurements) uses only the aggregate inputs in Git. Put the existing frozen model-input arrays under a workspace directory that preserves their original relative paths. `check` lists any missing files and the SHA-256 from the preparation receipt. It authenticates the prepared inputs and checks that the registered weights are installed. Workers check the weight bytes before loading them. The default probes and recovery share a pan-cancer matrix. Place it at `fdx_axis_study/extended_probes/pan_cancer_probe4/model_input.npy` or `fdx_axis_study/extended_probes/pan_cancer_probe3/model_input.npy`. Recovery also needs `fdx_axis_study/extended_probes/pan_cancer_probe3/targets.npz`. Retrieval needs `fdx_axis_study/extended_probes/prepared/model_input.npy`.

```bash
python -B probes/score.py check --study trajectory \
    --arm M1000_128d --step 558000 --input-root probe_inputs

python -B probes/score.py plan --study trajectory \
    --arm M1000_128d --step 558000 --input-root probe_inputs \
    --output probe_runs/trajectory_558000

sbatch --array=0-0 --output=probe_runs/trajectory_558000/slurm-%A_%a.out \
    probes/scoring/worker.sbatch \
    probe_runs/trajectory_558000

python -B probes/score.py status --output probe_runs/trajectory_558000
python -B probes/score.py collect --output probe_runs/trajectory_558000
```

The plan lists checkpoint indices in arm and step order, beginning at zero. The worker requests one `7g.79gb` GPU in the `gpu` partition per array task and respects Slurm device visibility. `status` prints the pending checkpoint indices for a retry. Completed probes are reused after their task keys and artifact checksums pass verification. `collect` requires every selected probe to pass those checks and writes `summary.csv` with `collection.json`. Choose a new run directory if checkpoint selection, input files, or method code changes.
