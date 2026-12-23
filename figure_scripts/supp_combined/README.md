# Supplementary figures

## Figure numbering

| Figure | Panels in order | Original files in `figures/` |
|---|---|---|
| [S1](Supplementary%20Figure%201%20-%20encoder%20architecture.pdf) | FoundationDX encoder architecture. | `supp5.pdf` |
| [S2](Supplementary%20Figure%202%20-%20pretraining%20choices%20and%20objectives.pdf) | A, pathway neighbors and patient matching at 36,000 updates. B, Reactome and KEGG trajectories for three pretraining objectives. | `supp1_compact.pdf` and `supp1.pdf`, page 2, panels A and B |
| [S3](Supplementary%20Figure%203%20-%20what%20pretraining%20adds.pdf) | A, gene partner retrieval. B, pathway neighborhood gains across cancers. | `supp3.pdf`, `supp2.pdf` |
| [S4](Supplementary%20Figure%204%20-%20mutation%20benchmark.pdf) | A, logistic regression and random forest. B, correlations among pooling methods. | `supp15.pdf`, `supp16.pdf` |
| [S5](Supplementary%20Figure%205%20-%20TCGA%20progression-free%20survival.pdf) | A, TCGA TD-AUC. B, TCGA Harrell’s C-index. | `supp4.pdf`, pages 1 and 2 |
| [S6](Supplementary%20Figure%206%20-%20cross-domain%20survival%20C-index.pdf) | A, Coxnet, BulkRNABERT and BulkFormer. B, FoundationDX. Both panels show within-TCGA and external C-indices. | `supp7.pdf`, `supp9.pdf` |
| [S7](Supplementary%20Figure%207%20-%20external%20cohort%20C-index.pdf) | A, Coxnet. B, BulkRNABERT. C, BulkFormer. All three compare external C-indices with FoundationDX across 19 cohorts. | `supp10.pdf`, `supp11.pdf`, `supp12.pdf` |

The assembly embeds Nimbus Sans at the final A4 print size. Bold panel letters and headings use 10 pt, labels 9 pt and table entries and ticks 8 pt. The architecture title on S1 uses 12 pt. S2A uses the [same comparisons](../scripts/supp1_compact.py) as the standalone compact figure, with wider columns for the larger type.

## Rebuild the supplements

Run the following command at the repository root to assemble all seven PDFs from the [standalone figures](../figures/) and [plotting inputs](../plot_data/). The default destination is `paper_outputs/supp_combined/`. Use `--output` to choose another directory. The script protects the published PDFs from being overwritten.

```bash
python -B figure_scripts/scripts/assemble_supplements.py
```
