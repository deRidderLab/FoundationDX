# Reproducing the FoundationDX paper

Use Python 3.11 or later for the release tools. Headless paper rendering also needs R, Matplotlib, NumPy, Pillow and Ghostscript. Install the [Python figure requirements](requirements-figures.txt). See [figure instructions](../figure_scripts/README.md) for the panel-specific environment. The [BYOD environment](../bring_your_own_data/environment.yml) and [mutation runtime record](../mutation_tasks/config/runtime_versions.json) describe their separate PyTorch stacks.

## Selected probe figures

```bash
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
```

The [trajectory](../probes/m1000_trajectory/figures/three_probes_probe2_between_0_to_576000.pdf) uses 84 measured checkpoint positions. Its renderer checks the plotted numeric layers against the saved aggregate fixture, retains the epoch-775 marker and compares the resulting raster to the saved figure. The [nine-page pretraining comparison](../probes/pretraining_comparisons/three_probe_comparisons/pretraining_comparisons_three_probes.pdf) overlays models within each axis. It uses [810 values](../probes/pretraining_comparisons/three_probe_comparisons/plotted_values.csv), including the 64D versus 128D comparison. Install the aggregate-source bundle below and run `python -B paper_release/probe_figures.py prepare` to validate these values against their recorded inputs.

## Research assets

The Git clone includes the inference files for BYOD. Additional study assets for pretraining and analysis replay can be restored from an authorized mirror. The exact byte sizes, SHA-256 values and installation paths are in the [model manifest](../bring_your_own_data/assets/release.json) and [study bundle manifest](study_assets.json).

| Asset | Purpose and access |
|---|---|
| `m1000-epoch775-inference.zip` | Optional archive of the 13 inference files already present in Git. Its member identities also support restoration of the original training export. |
| `m1000-epoch775-training.pt` and `pretraining-support.zip` | Optimizer-bearing epoch-775 checkpoint and the export metadata, frozen data statistics, smoke fixtures and epoch-zero comparator. Use all three model files for the canonical pretraining directory. |
| `axis-single-slot-checkpoints.zip` | 84 checkpoint files across 14 models together with their receipts. The restore command installs them in `pretraining_comparisons/checkpoints/`. The [pretraining checkpoint registry](../pretraining_comparisons/checkpoints/registry.csv) identifies each arm and step. |
| `m1000-trajectory-checkpoints.zip` | The 10 available historical checkpoints and receipts for the 128D trajectory. The [trajectory registry](../probes/m1000_trajectory/checkpoints/registry.csv) also identifies 74 positions for which only historical weight hashes and probe results survived. |
| `probe-aggregate-sources.zip` | Nine original aggregate tables and configs used in the pretraining comparisons. |
| Survival and mutation expression, participant outcomes, individual predictions and locked fold membership | Authorized source or laboratory mirror. Use the [dataset inventory](../Datasets/asset_inventory.csv), [survival instructions](../survival_complete/PAPER_RELEASE.md) and [mutation instructions](../mutation_tasks/README.md). Files with individual GEO or TCGA accessions use the same access route. |
| Original pretraining input matrices and historical probe arrays | See [missing inputs and available checkpoints](../probes/provenance/RERUN_INPUTS.md). The normalized training and validation matrices require authorized access. The canonical training package verifies their original checksums before resuming. |

From the root of a fresh clone, install just the assets for the desired task. Use `--destination` to choose another working tree. A conflicting existing file produces an error.

```bash
python -B paper_release/study_assets.py restore /path/to/probe-aggregate-sources.zip
python -B paper_release/probe_figures.py prepare
python -B paper_release/study_assets.py restore /path/to/axis-single-slot-checkpoints.zip
python -B paper_release/study_assets.py restore /path/to/m1000-trajectory-checkpoints.zip
python -B paper_release/study_assets.py restore-pretraining --assets-dir /path/to/zenodo --destination .
```

## Full analyses and their limits

- **Survival.** The current aggregate is fixed Coxnet with the 454-patient primary-plus-metastatic SKCM analysis. The external one-model arms and LODO arms retain their study-specific corrections and splits. After restoring controlled predictions, run the current full check in the survival instructions.
- **Mutation.** Check public fold metrics against the 100-task panel in 16 cancers. The mutation restore command reads an authorized mirror and validates the original import manifest. The study README explains how to preview extraction, fitting, collection and independent baseline fits on Slurm.
- **Pretraining and probes.** The canonical [training program](../Pretraining/M1000_128D_best_validation_step_558000/train.py) resumes epoch 775 with the exact prepared ARCHS4 matrices. The [pretraining comparisons replay guide](PRETRAINING_COMPARISONS_REPLAY.md) provides a portable preflight and Slurm invocation for one registered native arm, including the additional source files required by the frozen verifier. The [input inventory](../probes/provenance/RERUN_INPUTS.md) identifies precisely which new inference, scoring and pretraining runs require missing data. Redrawing from saved measurements does not recover missing checkpoint weights or establish that a fresh training run reproduces those measurements.
- **Expression baselines.** The studies identify their historical checkpoint identities and expression coordinates. Maintain the [BulkFormer](../Pretraining/bulkformer/LICENSE) and [BulkRNABERT](../Pretraining/bulkrnabert/LICENSE.md) notices with any authorized reuse.

Preview jobs with the study-specific dry-run commands before submitting compute. A full training replay needs the original splits, appropriate environments and restored inputs. The [verification record](VERIFICATION.md) describes the checks performed on this release.
