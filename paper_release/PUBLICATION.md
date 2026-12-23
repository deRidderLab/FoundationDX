# FoundationDX publication handoff

The BYOD wheel and checksum are published in GitHub v1.0.0. Use the [BYOD guide](../bring_your_own_data/README.md#install-and-run-the-example) to install that release. [FoundationDX BYOD v1.0.0](https://github.com/deRidderLab/FoundationDX/releases/tag/v1.0.0)

## Before making the repository public

- Check that the [Evaluation Software License Agreement](../LICENSE.md) and its [Word copy](FoundationDx_EULA.docx) match, including the dependency table in Article 4.
- Confirm checkpoint and artwork redistribution permissions and applicable source-data terms. Preserve the [BulkFormer](../Pretraining/bulkformer/LICENSE) and [BulkRNABERT](../Pretraining/bulkrnabert/LICENSE.md) notices. [Redistribution notice](../bring_your_own_data/REDISTRIBUTION_NOTICE.md)
- Keep the [preferred citation](../CITATION.cff), [README](../README.md#citation-and-reuse) and [BYOD citation](../bring_your_own_data/CITATION.md) aligned with the [medRxiv preprint](https://www.medrxiv.org/content/10.64898/2026.12.22.26371247v1).
- Confirm the attribution for the supplied figures. Add version-specific links for the study assets and model deposit when available.
- Keep participant outcomes, individual predictions and user-submitted expression on their authorized access routes. The optional Ensembl mapping is supplied separately. [Dataset access and checksums](../Datasets/README.md#finding-and-verifying-files)

## Audit the Git index

From the repository root, optionally enable the maintainer hook and check the staged files before committing.

```bash
git config core.hooksPath .githooks
python -B paper_release/check_index.py --json
```

The audit checks blob sizes, exclusions, links, notebooks and common subject identifiers. The general size limit is 10 MiB. The checker verifies the exact bundled BYOD inference files against the frozen manifest.

## Verify the BYOD assets

From `bring_your_own_data/` in the BYOD environment:

```bash
python install_assets.py
python -m pytest -q tests
```

The installer verifies the 13 inference files. The tests include preprocessing and embedding comparisons against a synthetic reference and a saved-deployment round trip. [Asset manifest](../bring_your_own_data/assets/release.json) · [Verification record](VERIFICATION.md)

With the complete original training export, run `python -B bring_your_own_data/build_release.py` from the repository root to reproduce the inference ZIP mirrors and the separate optimizer-bearing training checkpoint in `release_assets/`.

## BYOD wheel release

The following rebuilds v1.0.0 from its tagged packaging commit. Use a Python 3.11 or later environment with `build` installed. It writes the wheel and checksum to a separate directory for comparison with the published assets.

```bash
release_dir="$PWD/dist/rebuild-v1.0.0"
mkdir -p "$release_dir"
build_dir=$(mktemp -d)
git archive 063636931c459891211910913e908c52a75dee14 bring_your_own_data | tar -xf - -C "$build_dir"
python -m build --wheel --outdir "$release_dir" "$build_dir/bring_your_own_data"
(cd "$release_dir" && sha256sum foundationdx_byod-1.0.0-py3-none-any.whl > SHA256SUMS)
```

For a future release, bump the package version and use a new GitHub tag. Build from the tested packaging commit and verify the downloaded wheel against its posted checksum. In a clean environment, install the wheel and compare the synthetic quickstart with the checkout run, including sample IDs, fold assignments, classes and probabilities. Attach the wheel and checksum to that version’s release. [Reader quickstart](../bring_your_own_data/README.md#install-and-run-the-example)
