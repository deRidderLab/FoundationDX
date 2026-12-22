# Probe 1 · Contextual gene pathway neighborhoods

The primary cohort contains 32 unique patients in each of the 33 TCGA cancers
(1,056 patients). Each patient contributes its first expression row in source
order. Patients are sampled without replacement from lexically sorted patient
IDs in each cancer with the fixed seed 20261012. The frozen manifest and
optimizer updates anchor the comparison across all 14 seed-0 models.

Encode the full canonical 19,205-gene profile. Apply FP32 log1p to raw TCGA
expression, normalize with the frozen ARCHS4 training mean and standard
deviation in FP64, and convert the model input to FP32. The context encoder
produces contextual tokens at evaluation. This readout uses the pre-pooling
tokens and fits no supervised readout.

Map Reactome and KEGG separately using their saved annotations. For each
collection, use as candidates the genes in at least one eligible pathway with
finite, nonzero tokens. Normalize valid tokens in FP64 and rank by cosine
similarity. Retrieve 20 nearest distinct genes, exclude the query itself, and
break ties in canonical gene order. Compute same-pathway neighbors above their
analytic random expectation for each annotated pathway. For a query in a pathway
with m valid candidate members among N valid candidates, the expected match count
is 20 × (m − 1) / (N − 1). The fraction above expectation is a descriptive
patient-level score.

Average patient scores within each cancer, then average the 33 cancers
equally. Two thousand fixed patient bootstrap draws within cancers supply the
pointwise 95% intervals. The same draw plan is reused across models,
checkpoints and paired initialization contrasts. Intervals describe patient
sampling conditional on training seed 0 and the pathway annotations.
