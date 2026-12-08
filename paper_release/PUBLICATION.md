# Publication handoff

The FoundationDX release candidate includes the paper code, aggregate plotting data, supplied artwork, and the 13 verified epoch-775 inference files used by BYOD. Activate the optional maintainer hook and check the Git index before creating a release commit.

```bash
git config core.hooksPath .githooks
python -B paper_release/check_index.py --json
```

The general limit is 10 MiB per file. The index checker allows the specific 16.99 MiB inference checkpoint and synthetic reference at their recorded paths and verifies the bytes against their SHA-256 values. Keep participant outcomes, individual predictions and user-submitted expression on their authorized access routes.

Public distribution is pending lab approval of the project license, checkpoint redistribution terms, supplied artwork credits and final citation. BulkFormer includes an MIT license. BulkRNABERT includes a CC BY-NC-SA 4.0 notice. Review those terms for the bundled source and preserve both notices. The Ensembl mapping is supplied separately by authorized users. Record the approved access routes and version-specific identifiers when they are available. [Redistribution notice](../bring_your_own_data/REDISTRIBUTION_NOTICE.md)
