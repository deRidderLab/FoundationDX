# Reproduce the FoundationDX paper

## Checks you can run from a clone

Run the commands below from the repository root. Start with Python 3.11 and the dependencies for the check you want to run.

| Goal | Start here |
|---|---|
| Redraw or verify the main and supplementary figures | [Figure guide and environment setup](../figure_scripts/README.md#redraw-from-a-clone) |
| Check the paper’s survival results | [TD-AUC tables and horizons](../survival_complete/README.md#paper-td-aucs) and [verification commands](../survival_complete/PAPER_RELEASE.md#check-the-public-results) |
| Check mutation fold metrics and task means | [Public mutation verification and CPU setup](../mutation_tasks/README.md#verify-the-paper-tables) |
| Run FoundationDX on your own data | [BYOD quickstart and release wheel](../bring_your_own_data/README.md#install-and-run-the-example) |

## Selected probe figures

Install the [Python figure requirements](requirements-figures.txt), then redraw the trajectory and pretraining comparisons from the tracked plotting data.

```bash
python -m pip install -r paper_release/requirements-figures.txt
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
```

The [trajectory](../probes/m1000_trajectory/figures/two_probes_0_to_576000.pdf) includes 84 checkpoint positions and marks the selected epoch-775 model. The [nine-page pretraining comparison](../probes/pretraining_comparisons/two_probe_comparisons/pretraining_comparisons_two_probes.pdf#page=2) overlays models within each comparison, using [630 aggregate measurements](../probes/pretraining_comparisons/two_probe_comparisons/plotted_values.csv).

To verify those measurements against the archived source aggregates, restore the small bundle and run `prepare`. This checks the trajectory, the comparison CSV and its layout against the published plotting inputs.

```bash
python -B paper_release/study_assets.py restore /path/to/probe-aggregate-sources.zip
python -B paper_release/probe_figures.py prepare
```

## Research assets

The Git checkout includes the 13 inference files used by BYOD. The additional archives below are for research replay. Use the [model manifest](../bring_your_own_data/assets/release.json) and [study bundle manifest](study_assets.json) for file identities. Request study downloads through the [dataset access guide](../Datasets/README.md#finding-and-verifying-files).

| Artifact | Use |
|---|---|
| `probe-aggregate-sources.zip` | Nine original aggregate tables and configs for verifying the pretraining comparisons. |
| `axis-single-slot-checkpoints.zip` | 84 checkpoint files and their receipts for 14 models. See the [pretraining checkpoint registry](../pretraining_comparisons/checkpoints/registry.csv). |
| `m1000-trajectory-checkpoints.zip` | The 10 available historical checkpoints and receipts. See the [128D trajectory registry](../probes/m1000_trajectory/checkpoints/registry.csv) for all 84 measured positions. |
| `m1000-epoch775-inference.zip`, `m1000-epoch775-training.pt`, and `pretraining-support.zip` | Together they restore the original 128D export, including the optimizer-bearing checkpoint, frozen preprocessing and smoke fixtures. The support ZIP also supplies the epoch-zero comparator. |
| `probe_export_2026-12-01.zip` and `single_slot_replacements.zip` | Original probe export and curated replacements used by the [64D comparison replay](PRETRAINING_COMPARISONS_REPLAY.md). |
| Original normalized ARCHS4 training and validation arrays | Required for both 128D continuation and 64D replay. Both manifests pin the same files. The two archives above and the 128D portable ZIP omit the arrays. |
| Survival and mutation expression, outcomes, individual predictions and locked folds | Obtain the exact versions listed in the [asset inventory](../Datasets/asset_inventory.csv) through the originating study or its authorized project mirror. |

Restore only the bundles needed for your task. From the repository root, use `study_assets.py restore /path/to/bundle.zip` for the two checkpoint collections. To restore the original 128D export, place the three epoch-775 assets in one directory and run:

```bash
python -B paper_release/study_assets.py restore-pretraining --assets-dir /path/to/model-downloads --destination .
```

Choose a separate checkout with `--destination` when you need to keep an existing tree intact. The installer checks the archived members and reports conflicting files.

## Full analyses and their limits

- **ARCHS4 and pretraining.** The [dataset guide](../Datasets/README.md#archs4-cancer-subset-for-pretraining) explains and reproduces the ARCHS4 v2.5 cancer subset. For exact continuation from epoch 775, the [training guide](../Pretraining/README.md#restoring-the-training-files) explains how to use the original normalized arrays.
- **Pretraining comparisons and probes.** Follow the [64D replay procedure](PRETRAINING_COMPARISONS_REPLAY.md) to stage its original inputs. The [probe input inventory](../probes/provenance/RERUN_INPUTS.md) lists the separate requirements for new probe scoring.
- **Survival.** Follow the [survival guide](../survival_complete/PAPER_RELEASE.md#check-a-hydrated-installation) to check a restored installation. The public benchmark includes fixed Coxnet and the expanded 454-patient TCGA SKCM cohort.
- **Mutation.** Follow the [mutation guide](../mutation_tasks/README.md#restore-benchmark-inputs) to restore the sealed inputs, preview the Slurm stages, or refit a baseline.
- **Third-party sources.** Preserve the [BulkFormer](../Pretraining/bulkformer/LICENSE) and [BulkRNABERT](../Pretraining/bulkrnabert/LICENSE.md) notices with any authorized reuse.

The [verification record](VERIFICATION.md) describes the checks performed on the release.
