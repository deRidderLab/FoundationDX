# Optional Ensembl annotation

Gene-symbol inputs use the checkpoint’s bundled gene order. For Ensembl inputs, obtain an authorized copy of the paper mapping CSV with headers `ensembl_id,gene_symbol`. BYOD checks the exact file against its recorded SHA-256. [Mapping provenance](ensembl_to_symbol.provenance.json)

Ask the [FoundationDX maintainers](https://github.com/deRidderLab/FoundationDX/issues) about access to `ensembl_to_symbol.csv`. Include the package version and mapping checksum in the request. Keep sample identifiers, expression and outcomes out of public issues.

Set `FOUNDATIONDX_ENSEMBL_MAPPING` to the file’s absolute path before running BYOD. Use `"gene_id_type": "ensembl"` in the input settings to select Ensembl inputs explicitly.

```bash
export FOUNDATIONDX_ENSEMBL_MAPPING=/path/to/ensembl_to_symbol.csv
```

In a Git checkout, you can also run `python -B install_assets.py --mapping /path/to/ensembl_to_symbol.csv` from `bring_your_own_data/` to verify and install the file under `assets/mappings/`.

The recorded mapping was derived from `geneid_symbol107.csv` by keeping protein-coding transcripts, dropping blank and ambiguous mappings, and sorting by stable gene ID. At lookup, BYOD strips numeric versions and `_PAR_Y` suffixes. It averages expression columns that map to the same gene symbol. The provenance record contains the source checksum and derivation. The exact annotation release and redistribution terms still need confirmation.
