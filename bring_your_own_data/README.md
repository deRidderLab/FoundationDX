# Bring your own data to FoundationDX

Use the frozen 128-dimensional M1000 encoder and a supervised low-rank bilinear head for binary classification, multiclass classification, regression, or survival. The encoder was selected by minimum full-validation pretraining loss at epoch 775, step 558,000. Its ordered input contains 19,205 genes. Deployment, scaling and fitting use the same local Python package in the CLI and notebook.

## Quickstart

The clone includes the epoch-775 inference model. From this directory, create the Python environment, check the inputs and fit a head on the supplied synthetic example.

```bash
conda env create -f environment.yml
conda activate foundationdx-byod
python run_byod.py --preflight-only
python run_byod.py
```

Open [the quickstart notebook](notebooks/BYOD_quickstart.ipynb) to choose inputs and configure a task, or edit [config.json](config.json) and run `python run_byod.py --config config.json`. The two example CSVs contain synthetic data and only 12 genes. The example's low-coverage override is for learning the file format. Use broad expression coverage and set `input.allow_low_overlap` to `false` on real data. Larger cohorts can require substantial CPU, GPU and token-cache storage. Preflight reports the expected size.

## Inputs and evaluation

Supply a CSV or TSV with one sample per row, a unique sample-ID column and one numeric column per gene. Supply labels or survival outcomes in a separate table keyed by sample ID. Gene symbols work immediately. Ensembl IDs require the original, checksum-pinned annotation mapping. An authorized copy can be installed with `python install_assets.py --mapping /path/to/ensembl_to_symbol.csv`. The mapping provenance is recorded under [assets/mappings](assets/mappings/README.md).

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
