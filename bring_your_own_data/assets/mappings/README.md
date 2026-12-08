# Optional Ensembl annotation

Gene-symbol expression uses the checkpoint's ordered gene symbols directly. For Ensembl inputs, supply the authorized two-column file with headers `ensembl_id,gene_symbol` using the installer’s `--mapping` option. Install the mapping separately after obtaining it through an authorized source. Its SHA-256, derivation and expected row count are in [the provenance record](ensembl_to_symbol.provenance.json).

The mapping was derived from the recorded `geneid_symbol107.csv` source. Restrict transcript rows to `protein_coding`, remove blank identifiers and symbols, retain unambiguous stable-ID-to-symbol mappings and sort by stable ID. Runtime removes numeric versions and PAR_Y suffixes before lookup and averages multiple columns mapping to the same gene symbol.
