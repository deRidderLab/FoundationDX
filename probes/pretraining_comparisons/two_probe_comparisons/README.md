# Pretraining comparisons across two probes

Pages 2–10 of the [full comparison PDF](../../../figure_scripts/figures/supp1.pdf#page=2) compare pretraining designs using the same two probes as the trajectory on page 1. The nine pages cover 16 registered pairwise comparisons and 15 distinct models, each with a single PMA slot. All nine comparisons use seed 0 at 0, 1,800, 3,600, 7,200, 18,000 and 36,000 optimizer updates. The data table contains 630 measurements across 90 model and checkpoint combinations. [Supplementary Figure 1, pages 2–10](../../../figure_scripts/figures/supp1.pdf#page=2) · [Plotted values](../../../figure_scripts/plot_data/supp1_values.csv) · [Page layout](../../../figure_scripts/plot_data/supp1_layout.json)

| Panels | Measurement |
|---|---|
| A and B · Probe 1 | Reactome and KEGG pathway-neighbor matches above chance among the top 20, aggregated across 32 patients in each of 33 TCGA cancers. The plots show the saved pointwise 95% patient-bootstrap intervals. |
| C and D · Probe 2 | Native matching energies for the same patient, another patient of the same cancer, and other cancers, followed by the two differences. The summaries weight the 33 cancers equally. |

Headings name the design choice and legends describe its settings. The table below maps the curves to the run IDs in the source data. On page 6 each legend column describes one matched pair. Solid lines with circles show one target view and dashed lines with triangles show eight. Pages 7 and 8 group the curves by target count. Panel C separates the three matching conditions and panel D separates the two gap definitions. The plots within each panel share a vertical scale. Compare energy magnitudes within the same objective and alignment method.

Page 4 shows three 64D models with disjoint context and target views. B and S70D each use one target view. The green squares show 1,000 context genes and eight target views of 1,000 genes each. This series reuses the 64D measurements from pages 6 and 10.

| PDF page | Heading | Run IDs in legend order |
|---|---|---|
| 2 | Pretraining objective | B vs R, B vs J |
| 3 | Context and target size | B vs S250 |
| 4 | View geometry and target count | B vs S70D with M1000 (64D) as a reference |
| 5 | Context–target overlap | S70D vs S70O |
| 6 | Number of target views | B vs M1000, S250 vs M250, S70O vs M70, P70 vs P70-8, D70 vs D70-8 |
| 7 | Encoder architecture | P70 vs D70, P70-8 vs D70-8 |
| 8 | JEPA alignment | S70O vs P70, M70 vs P70-8 |
| 9 | Reconstruction decoder | B vs Q1 |
| 10 | Gene embedding dimension | `M1000` (64D) vs `M1000_128d` (128D) |

From the repository root, use `python -B figure_scripts/paper.py verify supp1 --output paper_outputs/figures` to redraw and verify all ten pages from the checked-in inputs. In a hydrated research checkout, `python -B figure_scripts/paper.py prepare supp1 --output rebuilt_inputs` checks the saved source aggregates and rebuilds the three plotting inputs. [Supplement script](../../../figure_scripts/scripts/supp1.py) · [Comparison renderer](plot.py)
