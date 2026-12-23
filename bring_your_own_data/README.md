# Bring your own data to FoundationDX

FoundationDX BYOD fits a low-rank bilinear head for binary classification, multiclass classification, regression, or survival. It uses the frozen 128-dimensional M1000 encoder selected by pretraining validation loss at epoch 775 (558,000 updates).

BYOD is available for academic research under the [FoundationDX Evaluation Software License Agreement](LICENSE.md). Review it before installation. The wheel includes the agreement in `.dist-info/licenses/LICENSE.md`.

## Install and run the example

Download `foundationdx_byod-1.0.1-py3-none-any.whl` and `SHA256SUMS` from [FoundationDX BYOD v1.0.1](https://github.com/deRidderLab/FoundationDX/releases/tag/v1.0.1). The wheel includes the encoder, its gene order, and its frozen normalization statistics. Use Python 3.11 or later and run these commands from the download directory.

```bash
sha256sum --check SHA256SUMS
python -m pip install ./foundationdx_byod-1.0.1-py3-none-any.whl
foundationdx-byod init my-study
cd my-study
foundationdx-byod run --config config.json --preflight-only
foundationdx-byod run --config config.json
```

The example uses 20 synthetic samples for binary classification. The run writes held-out predictions to `outputs/<run_name>/predictions.csv`, evaluation scores to `metrics.csv`, and a fitted model bundle to `deployment/` in the same run directory.

For Jupyter, add the notebook dependencies by installing the wheel with `python -m pip install './foundationdx_byod-1.0.1-py3-none-any.whl[notebook]'` from the download directory. Open `notebooks/BYOD_quickstart.ipynb` in the study created by `init`.

## Use your own data

Supply two CSV or TSV files for training. Give each sample a unique ID and put one numeric column per gene in the expression file. Put outcomes in a separate file with the same sample IDs. These two rows illustrate the layout used by the binary example.

**Expression**

```csv
sample_id,A1BG,A1CF,A2M
S01,2.10,0.21,7.02
S02,2.42,0.20,7.31
```

**Outcomes**

```csv
sample_id,response
S01,nonresponder
S02,responder
```

In `config.json`, set `input.expression`, `input.outcomes`, and `input.sample_id_column`. Relative paths are resolved from the directory containing the config. Choose a new `run_name` and set `task.type` and `task.columns` for your outcome. Replace the example column names below with the names in your outcomes file.

| `task.type` | `task.columns` | Outcome settings |
|---|---|---|
| `binary` | `{"label": "response"}` | Set `task.mappings.positive` and `task.mappings.negative` to your two labels. |
| `multiclass` | `{"label": "subtype"}` | Remove `task.mappings`. Set `task.class_order` if you need a specific class order. |
| `regression` | `{"target": "score"}` | Remove `task.mappings` and supply a numeric target. |
| `survival` | `{"time": "days", "event": "event"}` | Remove `task.mappings`. Use positive follow-up times and code events as `1` and censoring as `0`. |

Choose `input.scale` to match the expression values you supply.

| `input.scale` | Expression values |
|---|---|
| `tpm` | TPM |
| `log1p_tpm` | Natural log of TPM + 1 |
| `log2_tpm_plus_1` | Base-2 log of TPM + 1 |
| `log_expression` | Preprocessed log-expression, such as log-transformed microarray intensities |

The encoder uses its frozen pretraining statistics and gives missing model genes standardized zero. The synthetic example uses only 12 genes. **Set `input.allow_low_overlap` to `false` for your data.** Preflight reports how many of the 19,205 genes matched and estimates token storage. Once the dependencies are installed, the gene-symbol workflow runs offline.

For Ensembl IDs, point `FOUNDATIONDX_ENSEMBL_MAPPING` at an authorized copy of the mapping. The package checks its SHA-256 when loading it. [Mapping access and provenance](assets/mappings/README.md)

```bash
export FOUNDATIONDX_ENSEMBL_MAPPING=/path/to/ensembl_to_symbol.csv
```

## Choose how to evaluate

The synthetic example uses `optimization.preset` set to `quick` to try a single rank of 16. For a first analysis of your own data, set it to `default` to compare ranks 16, 32 and 64 during inner validation. The `thorough` preset tests four ranks and three learning rates and takes longer. Record the preset you used.

- `nested_cv` scores held-out folds and fits a deployment model on all labeled samples.
- `external_validation` tunes and fits on the training cohort and scores an independent cohort supplied in `external.expression` and `external.outcomes`.
- `predict_only` scores new samples using a previously saved bundle in `deployment.bundle`.

Survival evaluation reports Harrell’s C-index. You can also load a saved bundle from Python. [Configuration schema](schemas/config.schema.json)

```python
from foundationdx_byod import load_deployment, predict

model = load_deployment("outputs/my_run/deployment")
predictions = predict(model, "new_expression.tsv", output_path="new_predictions.csv")
```

## Run from a checkout

The FoundationDX Git checkout includes the inference files. Run these commands from `bring_your_own_data/`.

```bash
conda env create -f environment.yml
conda activate foundationdx-byod
python run_byod.py --preflight-only
python run_byod.py
```

Run `python install_assets.py` from this directory to verify the 13 bundled inference files against the [asset manifest](assets/release.json). See the [citation notes](CITATION.md) and [redistribution notice](REDISTRIBUTION_NOTICE.md) for reuse.
