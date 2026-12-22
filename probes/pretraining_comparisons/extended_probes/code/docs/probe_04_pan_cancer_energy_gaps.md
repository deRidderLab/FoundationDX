# Probe 2 · Pan-cancer matching energies and gaps

The two panels follow the energy-curve and gap layout in the supplied
`Picture 1111.png`. The underlying frozen inference, cohort, masks and native
energy definitions are unchanged from
[the pan-cancer native-energy method](probe_04_pan_cancer_native_energy.md).
This is a new summary of those saved energies; no new inference is needed.

## Patients, references and energies

Reuse the fixed 32 unique patients from each of 33 cancers, including COAD (1,056 patients; cohort seed 20261012). Retain
each patient's first physical source expression row. All patients are anchors
and references at every checkpoint.

Five common disjoint 70/30 gene masks (13,443 / 5,762 genes), seed 20261017,
are shared across patients, cancers, models and checkpoints. For each mask and
anchor, the saved native energy compares the anchor-side prediction/readout
with references from real selected patients. It includes the checkpoint's
active weighted reconstruction/alignment terms and excludes batch-level
SIGReg. Preserve the trained context and target branches. See the
linked method for the exact reconstruction, centroid and predictor formulas.

For anchor a, average raw native energies over the five masks:

```text
self(a)  = E(a, a)
same(a)  = mean E(a, b) over the 31 other patients of a's cancer
other(a) = mean across the 32 other cancers of mean E(a, b) within that cancer
```

These backgrounds average all eligible selected references; there is no
sampled donor or donor-self correction. Frozen FP32 encoding and heads and
FP64 energy reductions are unchanged.

## Panel 1: the three energy curves

For each model/checkpoint, average self, same and other over the 32 anchors
within a cancer, then average the 33 cancer means equally. Plot the resulting
three curves against optimizer updates:

- Same patient: mean self energy.
- Same cancer: mean energy against other patients of the same cancer.
- Other cancer: mean energy against patients from other cancers.

The axis is **native prediction energy (weighted MSE terms)**. These are raw
energies: no centering, scale normalization or subtraction from initialization.
Lower energy denotes a closer match under that checkpoint's native criterion.
Lower self energy alone does not show sample discrimination.

## Panel 2: patient and cancer energy gaps

Use the following definitions, inferred from the two gap curves in the supplied
reference image and stated explicitly in the report:

```text
patient gap(a) = same(a) - self(a)
cancer gap(a)  = other(a) - same(a)
```

Average each gap over patients within cancers, then equally over cancers.
Linearity means these are also the differences of the three mean energy curves.
Positive patient gap means the anchor matches itself better than alternative
patients of its cancer. Positive cancer gap means same-cancer alternatives have
lower energy than other-cancer alternatives. Both positive imply the desired
ordering of **mean** energies. That is not the fraction of patients satisfying
the order, and a positive mean can conceal negative gaps in some patients.

The cancer gap is deliberately **other minus same**, rather than other minus
self. The latter equals the sum of these two gaps and would combine patient
identity and cancer identity. Gap units are native energy, not percentages or
percentage points.

## Comparisons and limitations

Use all 84 available checkpoints of the 14 seed-0 models. PMA64 recovery and
other probe results are separate diagnostics. There is no assumed chance line
for raw energy; zero is the natural gap reference. These panels show point
estimates, not confidence intervals. The figures use saved patient-bootstrap intervals for Probe 1.

Native criteria differ across loss and alignment families: expression-only
uses reconstruction, JEPA-only uses alignment, and combined models use both.
Their scales can also change with training. Therefore neither raw energy nor
gap magnitude provides a universal ranking across those families. A positive
gap is evidence of preference under the model's own criterion, not proof of
absence of collapse or clinical usefulness. There is no Transformer evaluation
or rescaling to Transformer epochs in this axis study.

`../pan_cancer_energy_gaps.py` derives the curves from the checksum-verified
`../pan_cancer_probe4/per_cancer.csv`, verifies them independently against the
105,600 saved patient-level rows, and exports `../pan_cancer_energy_gaps/summary.csv`
and `per_cancer.csv`. The previous ordering-percent figures and cancer heatmap
remain available in the earlier report, rather than occupying panels in this
revision.
