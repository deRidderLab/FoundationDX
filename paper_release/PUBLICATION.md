# Publication handoff

The FoundationDX release candidate includes the paper code, aggregate plotting data, supplied artwork, and the 13 verified epoch-775 inference files used by BYOD. Activate the optional maintainer hook and check the Git index before creating a release commit.

```bash
git config core.hooksPath .githooks
python -B paper_release/check_index.py --json
```

The general limit is 10 MiB per file. The index checker allows the specific 16.99 MiB inference checkpoint and synthetic reference at their recorded paths and verifies the bytes against their SHA-256 values. Keep participant outcomes, individual predictions and user-submitted expression on their authorized access routes.

Public distribution is pending lab approval of the project license, checkpoint redistribution terms, supplied artwork credits and final citation. BulkFormer includes an MIT license. BulkRNABERT includes a CC BY-NC-SA 4.0 notice. Review those terms for the bundled source and preserve both notices. The Ensembl mapping is supplied separately by authorized users. Record the approved access routes and version-specific identifiers when they are available. [Redistribution notice](../bring_your_own_data/REDISTRIBUTION_NOTICE.md)

## BYOD 1.0.0 draft release

Build the wheel from the packaging commit in a clean export. From the repository root, use a Python 3.11+ build environment with `build` installed. These commands create the wheel and checksum in `dist/v1.0.0/`.

```bash
release_dir="$PWD/dist/v1.0.0"
mkdir -p "$release_dir"
build_dir=$(mktemp -d)
git archive HEAD bring_your_own_data | tar -xf - -C "$build_dir"
python -m build --wheel --outdir "$release_dir" "$build_dir/bring_your_own_data"
(cd "$release_dir" && sha256sum foundationdx_byod-1.0.0-py3-none-any.whl > SHA256SUMS)
```

The build verifies every inference file against the release manifest and checks wheel contents against the source. Before uploading, install the wheel in a fresh environment outside the checkout, then follow the reader quickstart. Compare the 20 synthetic held-out predictions with the checkout run, including sample IDs, fold assignments, classes and probabilities. [Reader quickstart](../bring_your_own_data/README.md)

From the tested packaging commit, a maintainer authenticated to GitHub with write access can push the commit, create the draft, and check the uploaded bytes. Use a fresh download directory for verification. The tag and package version are both 1.0.0.

```bash
set -e
repo=deRidderLab/FoundationDX
target=$(git rev-parse HEAD)
git push origin HEAD:refs/heads/main
gh release create v1.0.0 \
  dist/v1.0.0/foundationdx_byod-1.0.0-py3-none-any.whl dist/v1.0.0/SHA256SUMS \
  --repo "$repo" --target "$target" --draft --title "FoundationDX BYOD 1.0.0" \
  --notes "Install the wheel with pip, then run foundationdx-byod init my-study. Includes the frozen epoch-775 encoder and the synthetic quickstart."
gh release view v1.0.0 --repo "$repo" --json isDraft,tagName,targetCommitish,assets,url
download_dir=$(mktemp -d)
gh release download v1.0.0 --repo "$repo" --dir "$download_dir"
cmp dist/v1.0.0/SHA256SUMS "$download_dir/SHA256SUMS"
(cd "$download_dir" && sha256sum --check SHA256SUMS)
```

If the draft already exists, inspect its target and assets before retrying. Keep the release in draft until distribution approval.
