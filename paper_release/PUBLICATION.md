# FoundationDX publication and release checks

The laboratory approved distribution of FoundationDX under the [Evaluation Software License Agreement](../LICENSE.md). The [Word copy](FoundationDx_EULA.docx) and the [BYOD package copy](../bring_your_own_data/LICENSE.md) include the dependency table in Article 4. The wheel contains the same agreement in its license metadata directory. [Install BYOD v1.0.1](../bring_your_own_data/README.md#install-and-run-the-example)

## Before making the repository public

- Keep the approved agreement with the code and the wheel. Preserve the [BulkFormer](../Pretraining/bulkformer/LICENSE) and [BulkRNABERT](../Pretraining/bulkrnabert/LICENSE.md) notices. [Redistribution notice](../bring_your_own_data/REDISTRIBUTION_NOTICE.md)
- Keep the [preferred citation](../CITATION.cff), [README](../README.md#citation-and-reuse) and [BYOD citation](../bring_your_own_data/CITATION.md) aligned with the [medRxiv preprint](https://www.medrxiv.org/content/10.64898/2026.12.22.26371247v1).
- Preserve attribution for supplied artwork and check exports for private file paths.
- Keep participant outcomes, individual predictions and user-submitted expression on their authorized access routes. The optional Ensembl mapping is supplied separately. [Dataset access and checksums](../Datasets/README.md#finding-and-verifying-files)

## Audit the Git index

From the repository root, optionally enable the maintainer hook and check the staged files before committing.

```bash
git config core.hooksPath .githooks
python -B paper_release/check_index.py --json
```

The audit checks file sizes, exclusions, links, notebooks, common subject identifiers and plain-text local paths in PDFs and probe JSON files. The general size limit is 10 MiB. The checker compares the two license copies and verifies the bundled BYOD inference files against the frozen manifest.

## Verify the BYOD assets

Run these commands from `bring_your_own_data/` in the BYOD environment.

```bash
python install_assets.py
python -m pytest -q tests
```

The installer verifies the 13 inference files. The tests include preprocessing and embedding comparisons against a synthetic reference and a saved-deployment round trip. [Asset manifest](../bring_your_own_data/assets/release.json) · [Verification record](VERIFICATION.md)

With the complete original training export, run `python -B bring_your_own_data/build_release.py` from the repository root to reproduce the inference ZIP mirrors and the separate optimizer-bearing training checkpoint in `release_assets/`.

## BYOD wheel release

To rebuild [v1.0.1](https://github.com/deRidderLab/FoundationDX/releases/tag/v1.0.1), run these commands from a clone with the release tag available. Use Python 3.11 or later with `build` installed. The build compares the package license with the agreement at the repository root and checks the 13 inference files.

```bash
release_dir="$PWD/dist/rebuild-v1.0.1"
mkdir -p "$release_dir"
build_dir=$(mktemp -d "$release_dir/source.XXXXXXXX")
git archive v1.0.1 LICENSE.md bring_your_own_data | tar -xf - -C "$build_dir"
python -m build --wheel --outdir "$release_dir" "$build_dir/bring_your_own_data"
(cd "$release_dir" && sha256sum foundationdx_byod-1.0.1-py3-none-any.whl)
```

Compare the digest with the downloaded `SHA256SUMS`. For future releases, use a new version and tag. Verify the downloaded wheel and run the [synthetic example](../bring_your_own_data/README.md#install-and-run-the-example) in a clean environment before announcing the release.
