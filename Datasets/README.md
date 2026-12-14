# Datasets and references

You can check the aggregate results in the paper using the tables included in this repository. Follow the [survival](../survival_complete/PAPER_RELEASE.md#check-the-public-results) or [mutation](../mutation_tasks/README.md#verify-the-paper-tables) verification instructions. These checks do not require patient-level data.

[Data sources and citations](#data-sources-and-citations) · [ARCHS4 subset](#archs4-cancer-subset-for-pretraining) · [File inventory](#finding-and-verifying-files) · [Benchmark inputs](#reproducing-the-benchmarks)

## Data sources and citations

The links below point to the original studies, data archives and author-released files. If you reuse a dataset, cite the linked study and report the accession or release you used. Some archives require an access application.

### Pretraining and TCGA

| Data | Where to find them | Citation |
| --- | --- | --- |
| Human RNA-seq profiles used for pretraining | [ARCHS4 human gene-level v2.5](#archs4-cancer-subset-for-pretraining) | [Lachmann et al., *Nature Communications* (2018)](https://doi.org/10.1038/s41467-018-03751-6) |
| The Cancer Genome Atlas (TCGA) | [NCI Genomic Data Commons (GDC)](https://portal.gdc.cancer.gov/) | [The Cancer Genome Atlas Research Network, *Nature Genetics* (2013)](https://doi.org/10.1038/ng.2764) |
| TCGA clinical outcome reference | [Pan-Cancer Atlas](https://gdc.cancer.gov/about-data/publications/pancanatlas) | [Liu et al., *Cell* (2018)](https://doi.org/10.1016/j.cell.2018.02.052) |
| Cancer driver gene reference | [IntOGen catalogue](https://www.intogen.org/download) | [Martínez-Jiménez et al., *Nature Reviews Cancer* (2020)](https://doi.org/10.1038/s41568-020-0290-x) |

The survival benchmark covers 25 TCGA projects. The mutation benchmark uses 16 of those projects. Each code below links to its GDC project page.

| Benchmarks | TCGA projects |
| --- | --- |
| Survival and mutation | [BLCA](https://portal.gdc.cancer.gov/projects/TCGA-BLCA), [BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA), [CESC](https://portal.gdc.cancer.gov/projects/TCGA-CESC), [COAD](https://portal.gdc.cancer.gov/projects/TCGA-COAD), [ESCA](https://portal.gdc.cancer.gov/projects/TCGA-ESCA), [HNSC](https://portal.gdc.cancer.gov/projects/TCGA-HNSC), [KIRC](https://portal.gdc.cancer.gov/projects/TCGA-KIRC), [LGG](https://portal.gdc.cancer.gov/projects/TCGA-LGG), [LIHC](https://portal.gdc.cancer.gov/projects/TCGA-LIHC), [LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD), [LUSC](https://portal.gdc.cancer.gov/projects/TCGA-LUSC), [PAAD](https://portal.gdc.cancer.gov/projects/TCGA-PAAD), [SARC](https://portal.gdc.cancer.gov/projects/TCGA-SARC), [STAD](https://portal.gdc.cancer.gov/projects/TCGA-STAD), [THCA](https://portal.gdc.cancer.gov/projects/TCGA-THCA), [UCEC](https://portal.gdc.cancer.gov/projects/TCGA-UCEC) |
| Survival only | [GBM](https://portal.gdc.cancer.gov/projects/TCGA-GBM), [KIRP](https://portal.gdc.cancer.gov/projects/TCGA-KIRP), [OV](https://portal.gdc.cancer.gov/projects/TCGA-OV), [PCPG](https://portal.gdc.cancer.gov/projects/TCGA-PCPG), [PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD), [READ](https://portal.gdc.cancer.gov/projects/TCGA-READ), [SKCM](https://portal.gdc.cancer.gov/projects/TCGA-SKCM), [TGCT](https://portal.gdc.cancer.gov/projects/TCGA-TGCT), [THYM](https://portal.gdc.cancer.gov/projects/TCGA-THYM) |

We used curated TCGA expression matrices and labels for evaluation. The [asset inventory](asset_inventory.csv) identifies the prepared benchmark files. The clinical and driver gene references above provide background on the annotations. The repository does not include the full procedure for deriving the benchmark labels from the original records.

### ARCHS4 cancer subset for pretraining

We used the human gene-level **ARCHS4 v2.5** file, `human_gene_v2.5.h5`. This release uses Ensembl 107 annotations. The ARCHS4 release page lists its SHA-1 as `ae96de0519b9f008b0dc3a9f944ee9007daf2f6a`. [ARCHS4 versioned downloads](https://maayanlab.cloud/archs4/download.html)

1. Read the HDF5 sample metadata and retain `transcriptomic` libraries with an ARCHS4 single-cell probability below 0.5. Require a tissue mention in the sample characteristics or source name. Exclude samples mentioning a cell line or cell type in the characteristics, source name, or title. This left 137,640 profiles.
2. Expand the 50 most frequent descriptors in the GEO characteristics and combine the disease and disease-state fields. Exclude whole-name matches to human cell lines from Cellosaurus 51.0, using case-sensitive matching and skipping numeric names, `N`, and `NA`. Then exclude organoid and xenograft or explant mentions. These stages left 128,947, 126,941, and 124,666 profiles, respectively. [Cellosaurus release 51](https://zenodo.org/records/14527217) · [Bairoch (2018)](https://doi.org/10.7171/jbt.18-2902-002)
3. Classify the remaining profiles by metadata keywords. Explicit healthy or cancer-adjacent normal terms take precedence over cancer terms, which take precedence over other disease terms. The notebook labeled unmatched profiles as healthy. The output contained **25,627 cancer**, 73,383 healthy, and 25,656 other-disease profiles. FoundationDX used the profiles classified as cancer by these rules.

The original `ARCHS4_cleaning_cleaned2.ipynb` export from 10 February 2025 produced `cancer_samples_indices_20250210.txt`. It has one column of zero-based HDF5 sample indices, with 25,627 unique rows. Its SHA-256 is `a1764890fbcdd256103fd134adb246a7444a5ad856fdc4f3713df6bd97184e27`. The [standalone selector](archs4_cancer_subset.py) reproduced that index file byte for byte using the original ARCHS4 HDF5 and Cellosaurus inputs. Download `cellosaurus.txt` from release 51. The notebook copy uses LF line endings and the archived Zenodo copy uses CRLF. Their text matches after line-ending normalization.

From the repository root, install the selector’s dependencies and run it with local copies of both inputs.

```bash
python -m pip install h5py numpy 'polars==1.33.1'
python -B Datasets/archs4_cancer_subset.py \
  --archs4 /path/to/human_gene_v2.5.h5 \
  --cellosaurus /path/to/cellosaurus.txt \
  --output cancer_samples_indices.tsv
sha256sum cancer_samples_indices.tsv
```

The selector produces sample membership. Pretraining took log1p-transformed TPM from `archs4_cancer_tpm_protein_coding_log1p_transposed.csv`, selected 19,205 genes in the frozen order, and standardized them using training-set statistics. The frozen split contains 23,064 training profiles and 2,563 validation profiles. For exact continuation, use the original normalized arrays and their checksums described in the [pretraining guide](../Pretraining/README.md).

### External survival cohorts

| Cancer | Dataset and access | Citation |
| --- | --- | --- |
| Breast | METABRIC · [EGA EGAS00000000083](https://ega-archive.org/studies/EGAS00000000083) · [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric) | [Curtis et al., *Nature* (2012)](https://doi.org/10.1038/nature10983) · [Pereira et al., *Nature Communications* (2016)](https://doi.org/10.1038/ncomms11479) · [Rueda et al., *Nature* (2019)](https://doi.org/10.1038/s41586-019-1007-8) |
| Breast | SCAN-B · [GEO GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) | [Brueffer et al., *JCO Precision Oncology* (2018)](https://doi.org/10.1200/PO.17.00135) |
| Colon | [GEO GSE14333](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE14333) | [Jorissen et al., *Clinical Cancer Research* (2009)](https://doi.org/10.1158/1078-0432.CCR-09-1431) |
| Colon | [GEO GSE33113](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33113) | [de Sousa e Melo et al., *Cell Stem Cell* (2011)](https://doi.org/10.1016/j.stem.2011.10.008) |
| Colon | [GEO GSE39582](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE39582) | [Marisa et al., *PLOS Medicine* (2013)](https://doi.org/10.1371/journal.pmed.1001453) |
| Colon | Sidra–LUMC AC-ICAM (SILU) · [cBioPortal](https://www.cbioportal.org/study/summary?id=coad_silu_2022) | [Roelands et al., *Nature Medicine* (2023)](https://doi.org/10.1038/s41591-023-02324-5) |
| Melanoma | [GEO GSE22153](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE22153) | [Jönsson et al., *Clinical Cancer Research* (2010)](https://doi.org/10.1158/1078-0432.CCR-09-2509) |
| Melanoma | [GEO GSE54467](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE54467) | [Jayawardana et al., *International Journal of Cancer* (2015)](https://doi.org/10.1002/ijc.29047) |
| Melanoma | Anti-CTLA-4 · [Expression](https://github.com/vanallenlab/VanAllen_CTLA4_Science_RNASeq_TPM) · [Clinical data](https://www.cbioportal.org/study/summary?id=skcm_dfci_2015) | [Van Allen et al., *Science* (2015)](https://doi.org/10.1126/science.aad0095) |
| Melanoma | [GEO GSE91061](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91061) | [Riaz et al., *Cell* (2017)](https://doi.org/10.1016/j.cell.2017.09.028) |
| Melanoma | [ENA PRJEB23709](https://www.ebi.ac.uk/ena/browser/view/PRJEB23709) · [Expression](https://github.com/miabioinformatics/Gide_Quek_CancerCell2019) · [Clinical data](https://www.cbioportal.org/study/summary?id=mel_iatlas_gide_2019) | [Gide et al., *Cancer Cell* (2019)](https://doi.org/10.1016/j.ccell.2019.01.003) |
| Melanoma | Anti-PD-1 · [Supplementary Data 2 and clinical tables](https://www.nature.com/articles/s41591-019-0654-5#Sec32) | [Liu et al., *Nature Medicine* (2019)](https://doi.org/10.1038/s41591-019-0654-5) |
| Melanoma | [GEO GSE190113](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE190113) | [Farshidfar et al., *Nature Communications* (2022)](https://doi.org/10.1038/s41467-022-28566-4) |
| Soft tissue sarcoma | [GEO GSE21050](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE21050) | [Chibon et al., *Nature Medicine* (2010)](https://doi.org/10.1038/nm.2174) |
| Soft tissue sarcoma | [GEO GSE30929](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE30929) | [Gobble et al., *Cancer Research* (2011)](https://doi.org/10.1158/0008-5472.CAN-10-3588) |
| Soft tissue sarcoma | [GEO GSE40018](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40018) and [GSE40021](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40021) | [Lagarde et al., *Journal of Clinical Oncology* (2013)](https://doi.org/10.1200/JCO.2012.46.0147) |
| Soft tissue sarcoma | [GEO GSE72545](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72545) | [Okada et al., *Cancer Discovery* (2016)](https://doi.org/10.1158/2159-8290.CD-15-1481) |
| Soft tissue sarcoma | [GEO GSE271517](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE271517) | [Chen et al., *Advanced Science* (2024)](https://doi.org/10.1002/advs.202404510) |

For leave-one-dataset-out evaluation, we held out the Liu and Van Allen melanoma cohorts together because they share [dbGaP phs000452](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000452). We also held out GSE40018 and GSE40021 together as parts of the same [GEO SuperSeries GSE40025](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40025).

### Reference data for the representation probes

| Reference | Resource | Citation |
| --- | --- | --- |
| Reactome pathways | [Reactome downloads](https://reactome.org/download/) | [Milacic et al., *Nucleic Acids Research* (2024)](https://doi.org/10.1093/nar/gkad1025) |
| KEGG pathways | [KEGG PATHWAY](https://www.kegg.jp/kegg/pathway.html) · [KEGG_2021_Human in Enrichr](https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=KEGG_2021_Human) | [Kanehisa and Goto, *Nucleic Acids Research* (2000)](https://doi.org/10.1093/nar/28.1.27) |
| Colorectal cancer consensus molecular subtypes (CMS) | [Study and supplementary files](https://www.nature.com/articles/nm.3967#Sec19) | [Guinney et al., *Nature Medicine* (2015)](https://doi.org/10.1038/nm.3967) |

## Finding and verifying files

The [asset inventory](asset_inventory.csv) lists the files used in both benchmarks. The `access` column tells you where to get each file.

| Access | Where to find the file |
| --- | --- |
| `Git` | Included in this repository. |
| `authorized source` | Obtain the file from the study or collection named in the `source` column, subject to its access requirements. |
| `authorized mirror` | Request the exact file used in the paper from the study’s data custodian. |

Use `expected_path` to locate each file relative to the repository root. Compare its size in bytes and SHA-256 checksum with the `bytes` and `sha256` columns. For a manifest, these values describe the manifest itself.

## Reproducing the benchmarks

To rerun training, use the same prepared inputs and fixed patient folds as the paper. The original study downloads alone do not include these fold assignments.

- **Survival.** The [cohort sources](../figure_scripts/README.md#survival-cohort-labels) link the figure labels to the original studies. The [cohort configuration](../survival_complete/workflow/config/datasets.json) records eligibility and grouping. Follow the [survival guide](../survival_complete/PAPER_RELEASE.md#preview-or-rerun-a-study) to restore the inputs and folds.
- **Mutation.** Follow the [mutation guide](../mutation_tasks/README.md#restore-benchmark-inputs) to restore and verify the prepared inputs from an authorized mirror.

### TCGA melanoma (SKCM)

The 25-cancer survival benchmark includes both primary and metastatic melanoma samples (454 patients, 322 progression-free survival events). Place the labels at `Datasets/PFS_TCGA/pfs_SKCM.csv` and the two expression matrices and annotation file in `Datasets/PFS_TCGA/skcm_source_expression/`. The [SKCM configuration](../survival_complete/workflow/config/tcga_skcm.json) lists the filenames and checksums.
