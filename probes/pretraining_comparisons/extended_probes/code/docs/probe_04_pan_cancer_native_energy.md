# Probe 2 · Pan-cancer native matching energy

## Cohort and fixed comparisons

Reuse Probe 1's existing cohort: 32 randomly selected unique patients from each
of 33 TCGA cancers, giving 1,056 patients. Selection used cohort seed 20261012
and the first expression row in source-file order for each patient. COAD
eligibility does not depend on CMS labels; 23 selected COAD patients have a CMS
label and nine do not. No new patient selection is performed. Probe 2 keeps
its separate, unchanged full 370-patient CMS-labelled COAD cohort.

All 1,056 patients serve as anchors and reference patients. For anchor a:

- Self reference: the same patient a.
- Same-cancer background: all 31 other selected patients of that cancer,
  excluding the anchor.
- Other-cancer background: average within each of the other 32 cancers,
  then average those 32 cancer means equally. Each contains 32 references.

Use five common disjoint gene masks generated once with seed 20261017.
Each mask divides the 19,205 model genes into A with 13,443 genes and B with
5,762 genes. The same five masks and reference panel apply to all cancers,
models and checkpoints. This is a common evaluation geometry, including for
models pretrained with smaller views or eight target views.

These are new pan-cancer inference results. The earlier LUAD/BRCA runs used
200 anchors per cancer and one sampled same-cancer and other-cancer donor per
draw. The new analysis changes both the cohort and the background averaging;
its scores should be interpreted within the new protocol.

## Frozen native energy

Encode each patient's A and B views with frozen checkpoint weights and the
stored training normalization. Shared models use the same encoder; dual
models use their trained context and target branches. Use evaluation
mode and FP32 encoder/head calculations, with autocast and TF32 disabled.

For each mask d and patient pair (a,b), calculate:

```text
reconstruction_d(a,b) = 0.5 * [MSE(decode(z_A(a), B), expression_B(b))
                             + MSE(decode(z_B(b), A), expression_A(a))]

centroid_alignment_d(a,b) = 0.25 * MSE(projector(z_A(a)), projector(z_B(b)))
predictor_alignment_d(a,b) = MSE(predictor(z_A(a)), z_B(b))

E_d(a,b) = saved_reconstruction_weight * reconstruction_d(a,b)
         + saved_alignment_weight * active_alignment_d(a,b)
```

MSE averages over genes or slot coordinates. Expression-only models include
only reconstruction, JEPA-only models only alignment, and combined models
both. Inactive heads do not contribute. SIGReg is excluded because it is a
batch-distribution regularizer rather than a per-pair data-fit energy.

Decoder predictions and projected/predicted embeddings are computed once per
patient and mask. Pairwise MSE uses the squared-distance identity in FP64,
after subtracting a common center to reduce cancellation. This avoids running
the model once per patient pair while retaining the native energy terms.
Numerical tests compare all terms against `Adapter.energy` for all 17 real
36,000-update checkpoints, with relative/absolute tolerance 3e-6. The observed
maximum native-energy difference was approximately 5.7e-7, reflecting FP64
pairwise reduction versus the earlier FP32 per-pair reduction. Frozen model
fingerprints are checked before and after inference.

## Patient, cancer and pan-cancer scores

First average raw energy over the five masks:

```text
E(a,b,t) = mean over five masks of E_d(a,b,t)
E_self(a,t) = E(a,a,t)
E_same(a,t) = mean E(a,b,t) over the 31 other patients of a's cancer
E_other(a,t) = equal mean of the 32 other cancer-specific reference means

full_order(a,t) = 1[E_self(a,t) < E_same(a,t) < E_other(a,t)]
cancer_score(c,t) = 100 * mean full_order(a,t) over the 32 anchors of cancer c
pan_cancer_score(t) = mean cancer_score(c,t) over all 33 cancers
improvement(t) = pan_cancer_score(t) - pan_cancer_score(0)
```

Improvement is measured in percentage points. Cancer-specific improvement
uses the same formula within each cancer. Strict inequalities are used;
ties fail the full order. Averaging energies precedes testing the order.
There is no donor-self subtraction and no assumed chance reference. Report
point estimates from training seed 0; these are not confidence intervals or
evidence of reproducibility across training seeds.

All 84 registered model/checkpoint combinations are evaluated. The original
15 models have steps 0, 1,800, 3,600, 7,200, 18,000 and 36,000.

## Plots and interpretation

Each axis figure keeps two patient matching panels: the equally weighted pan-cancer
full-order percentage over updates, and its change from initialization in
percentage points. A separate heatmap has 33 cancer rows and 14 model columns,
showing the change from step 0 to 36,000 updates. Its color scale is centered
at zero. The heatmap reveals variation that an overall mean can hide.

A higher score means more patients satisfy both own-patient preference and
the same-cancer versus other-cancer ordering under the specified backgrounds.
It is not patient identification accuracy among all references and does not
measure the size of the energy gaps. Native loss and alignment families use
different criteria, so neither the percentage scale nor baseline subtraction
makes them a universal measure of model quality. Keep the absolute score
beside the change from initialization, and interpret the matched model pairs
with their native criteria in mind. No clinical prediction claim follows from
this probe alone.

## Reproducibility

The isolated implementation is `../pan_cancer_probe4.py`. It preserves the
earlier scientific modules, checkpoints, patients and result caches.
`../test_pan_cancer_probe4.py` checks direct-head equivalence, self exclusion,
equal cancer weighting with unequal synthetic cohort sizes, strict ties, and
averaging before ordering.

`../pan_cancer_probe4/` contains the protocol, patient manifest, normalized
inputs, numerical validation, job information, per-checkpoint receipts,
per-draw self/same/other energies and reference-cancer means. After all runs
complete, `summary.csv`, `per_cancer.csv`, `patient_scores.csv.gz`,
`evidence_index.json` and `complete.json` provide the 100 overall scores,
3,300 cancer scores, 105,600 patient/checkpoint outcomes and their provenance.
