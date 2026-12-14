# Pretraining comparisons

Which pretraining choices affect what FoundationDX learns about genes and patients? We varied the training objective, the sets of genes shown to the model and the model architecture. We then measured how well the resulting representations captured pathway membership, colorectal cancer subtypes and patient identity.

[View the nine-page comparison](../probes/pretraining_comparisons/three_probe_comparisons/pretraining_comparisons_three_probes.pdf) · [View the plotted values](../probes/pretraining_comparisons/three_probe_comparisons/plotted_values.csv) · [Find the model pairs for each page](../probes/pretraining_comparisons/three_probe_comparisons/README.md)

## Experimental design

We evaluated each model at initialization and after 1,800, 3,600, 7,200, 18,000 and 36,000 optimizer updates. All models used a batch size of 32, training seed 0 and one pooling by multihead attention (PMA) slot.

The [core study](training/fdx_pretraining_comparisons/config.json) compared 14 models with 64-dimensional embeddings in 15 pairs across eight design choices. Page 9 adds a comparison of M1000 at 64 and 128 dimensions, bringing the total to 15 models and 16 pairwise comparisons.

**M1000 in the core study is the 64-dimensional model.** The [paper model](../Pretraining/README.md) has 128 dimensions and was selected at 558,000 updates. The [long-run trajectory](../probes/m1000_trajectory/README.md) follows that model through 576,000 updates.

## What changes on each page

A view is a set of genes sampled from one expression profile. The model uses a context view to predict information about one or more target views.

| PDF page | Design choice | Comparison |
| --- | --- | --- |
| 1 | Training objective | Combined loss compared separately with expression reconstruction alone and the joint embedding predictive architecture (JEPA) objective alone |
| 2 | View size | 1,000 or 250 genes in each view |
| 3 | Context and target sizes | Two sets of 1,000 genes or a 70/30 split of all 19,205 genes |
| 4 | Context and target overlap | Disjoint or independently sampled gene sets at the 70/30 sizes |
| 5 | Number of targets | One or eight target views per context |
| 6 | Encoder sharing | One shared encoder or two trainable encoders with separate weights for context and target |
| 7 | JEPA alignment | Align each view to the mean of the views or predict the target representation from the context |
| 8 | Expression decoder | A multilayer perceptron alone or with gene queries and attention |
| 9 | M1000 embedding width | 64 or 128 dimensions |

## Reading the three probes

- **Pathway membership (A–B).** Among each gene’s 20 nearest neighbours, how many more share a Reactome or KEGG pathway than expected by chance?
- **Colorectal cancer subtypes (C–D).** How far apart are patients from different consensus molecular subtypes? We measured mean cosine distance across the six subtype pairs in 370 TCGA colon cancer patients, using both gene representations and the pooled sample vector.
- **Patient matching (E–F).** How does the model’s matching energy change when two views come from the same patient, different patients with the same cancer, or patients with different cancers? Compare the gaps within each model because the energy scale depends on the training objective.

The shaded intervals and error bars in panels A–D show pointwise 95% patient-bootstrap intervals. We used one training seed, so these intervals describe uncertainty across patients only. Matching the number of optimizer updates does not guarantee equal computational cost.

## Reproducing the study

**Redraw the figures.** The repository includes all 810 measurements in the comparison. From the repository root, run the following command to regenerate the comparison PDF and the long-run trajectory without model weights or patient-level data.

```bash
python -B paper_release/probe_figures.py redraw --output paper_outputs/probes
```

**Restore checkpoints.** The [registry](checkpoints/registry.csv) lists six checkpoints for each of the 14 core models. The `installed` flag describes the original study environment. Git includes the registry and [checksums](../paper_release/study_assets.json). To obtain the 84 weight files, follow the [restoration instructions](../paper_release/REPRODUCTION.md#research-assets) for `axis-single-slot-checkpoints.zip`.

**Rerun training.** The [replay guide](../paper_release/PRETRAINING_COMPARISONS_REPLAY.md) describes how to verify the inputs and train a 64-dimensional model. The recorded check verified 42 of 48 required files. The remaining six files require authorized access. They include two expression matrices, three pathway files and a TCGA annotation workbook.

[Training code](training/fdx_pretraining_comparisons/train.py) · [Model definitions](training/fdx_pretraining_comparisons/models.py) · [Scientific protocol](training/fdx_pretraining_comparisons/science_protocol.json)
