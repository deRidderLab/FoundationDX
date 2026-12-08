# Bring your own data to FoundationDX

Use the frozen 128-dimensional M1000 encoder and a supervised low-rank bilinear head for binary classification, multiclass classification, regression, or survival. The encoder was selected by minimum full-validation pretraining loss at epoch 775, step 558,000. Its ordered input contains 19,205 genes. Deployment, scaling and fitting use the same local Python package in the CLI and notebook.

## Quickstart

Download the version 1.0.0 wheel and `SHA256SUMS` from the FoundationDX GitHub release. In a Python 3.11+ environment, run these commands from the download directory. The wheel includes the frozen encoder, gene order and normalization statistics.

```bash
sha256sum --check SHA256SUMS
python -m pip install ./foundationdx_byod-1.0.0-py3-none-any.whl
foundationdx-byod init my-study
cd my-study
foundationdx-byod run --config config.json --preflight-only
foundationdx-byod run --config config.json
```

The example fits a binary classification head on 20 synthetic samples. Find the held-out scores in `outputs/<run_name>/predictions.csv` and the fitted head in `outputs/<run_name>/deployment/`. To use the notebook, install the wheel with its notebook extra (`python -m pip install './foundationdx_byod-1.0.0-py3-none-any.whl[notebook]'` from the download directory) and open `notebooks/BYOD_quickstart.ipynb` in your study.

For your own data, set `input.expression` and `input.outcomes` in the study’s `config.json`, choose a new `run_name`, and configure the task columns and expression scale. The example uses just 12 genes to illustrate the file format. **Set `input.allow_low_overlap` to `false` for real data.** Preflight reports how many of the 19,205 genes matched and estimates token storage. Once the dependencies are installed, the gene-symbol workflow runs offline.

### Run directly from a checkout

From `bring_your_own_data/`, the original commands also run the bundled example.

```bash
conda env create -f environment.yml
conda activate foundationdx-byod
python run_byod.py --preflight-only
python run_byod.py
```

## Inputs and evaluation

Supply a CSV or TSV with one sample per row, a unique sample-ID column and one numeric column per gene. Supply labels or survival outcomes in a separate table keyed by sample ID. Gene symbols work immediately. Ensembl IDs require the original, checksum-pinned annotation mapping. Point `FOUNDATIONDX_ENSEMBL_MAPPING` at an authorized copy, for example with `export FOUNDATIONDX_ENSEMBL_MAPPING=/path/to/ensembl_to_symbol.csv`. The CLI and deployment API verify its SHA-256 when reading Ensembl inputs. The mapping provenance is recorded under [assets/mappings](assets/mappings/README.md).

Declare the expression scale as TPM, natural-log log1p TPM, log2(TPM + 1), or preprocessed log-expression using the corresponding option in the notebook. The encoder applies its frozen pretraining statistics. Missing model genes receive standardized zero. The schema requires explicit positive and negative labels for binary tasks. Survival data require a binary event indicator and strictly positive follow-up time.

Use `nested_cv` for out-of-fold evaluation and a deployment refit, `external_validation` to tune on the training cohort and score an independent cohort, and `predict_only` to score new samples using a previously saved head. The notebook and [configuration schema](schemas/config.schema.json) document fields for all modes.

```python
from foundationdx_byod import load_deployment, predict

model = load_deployment("outputs/my_run/deployment")
predictions = predict(model, "new_expression.tsv", output_path="new_predictions.csv")
```

## Validation and packaging

Run `python -m pytest -q tests` in the BYOD environment. The paper test verifies native preprocessing, contextual token and pooled embeddings against the original synthetic fixture, then fits and saves a two-sample synthetic bilinear head. It reloads the deployment and checks its predictions on the same input.

[Asset identities](assets/release.json) pin the 13 inference files. The 16.99 MiB checkpoint contains all 126 learned tensors from the best-validation training state. The original training file also contained AdamW and recovery state. Run `python install_assets.py` to verify every bundled file. Maintainers with the complete original training export can use `build_release.py` to reproduce the optional distribution archives.

The [redistribution notice](REDISTRIBUTION_NOTICE.md) and [citation](CITATION.md) describe pending public release metadata and permissions.
