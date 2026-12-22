"""Score the frozen panels with the same math as the historical runs."""

import csv
import gzip
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .contract import MATCHING, PAPER_NUMBERS, PATHWAYS, RECOVERY, RETRIEVAL, json_bytes, read_json


GENES = 19205
PAN_COUNTS = (32,) * 33
MATCH_METRICS = ("self_energy", "same_cancer_energy", "other_cancer_energy", "patient_gap", "cancer_gap")


def write_json(path, value):
    path.write_bytes(json_bytes(value))


def row(probe, metric, value, lower=None, upper=None, **metadata):
    return dict(probe=probe, paper_probe=PAPER_NUMBERS.get(probe), metric=metric, value=float(value),
                lower=lower, upper=upper, **metadata)


def save_rows(path, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel(data, folder, counts):
    x = np.load(data[f"{folder}/model_input.npy"], mmap_mode="r", allow_pickle=False)
    patients = read_json(data[f"{folder}/patients.json"])
    cancer = np.array([p["cancer"] for p in patients])
    if (x.shape != (sum(counts), GENES) or x.dtype != np.float32 or not np.isfinite(x).all()
            or len({p["patient"] for p in patients}) != len(patients)
            or sorted(Counter(cancer).values()) != sorted(counts)):
        raise ValueError(f"Invalid frozen scoring panel: {folder}")
    return x, patients, cancer


def matched_pan(data):
    x, patients, cancer = panel(data, MATCHING, PAN_COUNTS)
    if [p["pan_index"] for p in patients] != list(range(len(x))):
        raise ValueError("Pan-cancer expression matrix and patient roster use different row orders")
    return x, patients, cancer


def check_views(views, n_genes, sizes):
    if [v["draw"] for v in views] != list(range(5)):
        raise ValueError("Expected the five registered views in their frozen order")
    for view in views:
        a, b = [np.asarray(view[side]) for side in ("A", "B")]
        if (len(a), len(b)) != sizes or not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(b.dtype, np.integer):
            raise ValueError(f"Unexpected number or type of gene IDs in view {view['draw']}")
        ids = np.r_[a, b]
        if len(set(ids)) != len(ids) or ids.min() < 0 or ids.max() >= n_genes:
            raise ValueError(f"Overlapping or invalid gene IDs in view {view['draw']}")


@torch.inference_mode()
def pathway_arrays(adapter, x, membership, collections):
    from fdx_axis_study.math import collection_pathway_counts

    devices = {c: torch.as_tensor(membership[collections == c], device=adapter.device) for c in np.unique(collections)}
    hits = np.empty((len(x), len(membership)), dtype=np.float64)
    counts = np.empty_like(hits, dtype=np.int64)
    chance = np.empty_like(hits)
    quality = []
    for i, patient in enumerate(x):
        values = torch.as_tensor(np.array(patient[None], copy=True), device=adapter.device)
        tokens = adapter.backbone.encode_tokens(values)
        if not torch.isfinite(tokens).all():
            raise ValueError("Nonfinite full-profile contextual tokens")
        hits[i], counts[i], chance[i], diagnostics = collection_pathway_counts(
            tokens[0], membership, collections, k=20, block=256, threshold=1e-12, membership_devices=devices)
        if any(item["invalid_genes"] for item in diagnostics["collections"].values()):
            raise ValueError("Invalid annotated gene token")
        if i < 2:
            quality.append(diagnostics)
        if (i + 1) % 128 == 0:
            print(f"pathway_neighbors {i + 1}/{len(x)} patients", flush=True)
    return hits, counts, chance, quality


def pathway_metrics(hits, counts, chance, collections, cancer, weights):
    from fdx_axis_study.statistics import P1_METRICS, hit_metrics, interval, mean_bootstrap, pathway_means, pathway_support

    labels, basic, observed, expected = pathway_means(hits, counts, chance, collections)
    basic = np.concatenate([basic, pathway_support(observed, expected, collections)], axis=-1)
    overall, draws = mean_bootstrap(basic, weights)
    strata = np.unique(cancer)
    explicit = np.mean([basic[cancer == label].mean(0) for label in strata], axis=0)
    np.testing.assert_allclose(overall, explicit, rtol=1e-12, atol=1e-12)

    def format_metrics(point, samples, **metadata):
        point, samples = hit_metrics(point), hit_metrics(samples)
        summaries = []
        for i, label in enumerate(labels):
            for j, metric in enumerate(P1_METRICS):
                lo, hi = interval(samples[:, i, j])
                summaries.append(row("pathway_neighbors", metric, point[i, j], lo, hi, collection=label,
                                     cohort="balanced_pan_cancer", **metadata))
        return summaries, samples

    summary, bootstrap = format_metrics(overall, draws, group="overall", patients=len(cancer))
    cancer_summary = []
    for label in strata:
        indices = np.flatnonzero(cancer == label)
        point, draws = mean_bootstrap(basic, weights, indices)
        rows, _ = format_metrics(point, draws, cancer=str(label), patients=len(indices))
        cancer_summary.extend(rows)
    return summary, cancer_summary, dict(values=bootstrap, collections=np.asarray(labels), metrics=np.asarray(P1_METRICS))


def pathway_neighbors(adapter, data, output):
    x, patients, cancer = matched_pan(data)
    pan = read_json(data[f"{PATHWAYS}/pan_cancer_patients.json"])
    columns = ("patient", "cancer", "source_row", "union_row")
    if [[p[key] for key in columns] for p in patients] != [[p[key] for key in columns] for p in pan]:
        raise ValueError("Pathway bootstrap and expression matrix use different patient orders")
    genes = data[f"{PATHWAYS}/gene_names.txt"].read_text(encoding="utf-8").splitlines()
    with np.load(data[f"{PATHWAYS}/pathways.npz"], allow_pickle=False) as arrays:
        membership, collections, names = (arrays[k] for k in ("membership", "collections", "names"))
    if len(genes) != x.shape[1] or membership.shape != (len(names), len(genes)) or len(collections) != len(names):
        raise ValueError("Pathway annotation does not match the frozen gene universe")
    with np.load(data[f"{PATHWAYS}/bootstrap.npz"], allow_pickle=False) as arrays:
        weights = arrays["pan"]
    hits, counts, chance, quality = pathway_arrays(adapter, x, membership, collections)
    summary, cancer_summary, bootstrap = pathway_metrics(hits, counts, chance, collections, cancer, weights)
    np.savez_compressed(output / "pathway.npz", hits=hits, counts=counts, chance=chance, collections=collections,
                        pathway_names=names)
    np.savez_compressed(output / "bootstrap.npz", **bootstrap)
    write_json(output / "summary.json", summary)
    write_json(output / "cancer_summary.json", cancer_summary)
    write_json(output / "quality.json", [dict(q, patient=p["patient"]) for p, q in zip(patients, quality)])


def matching_arrays(adapter, x, cancer, groups, views):
    from fdx_axis_study.extended_probes.pan_cancer_probe4 import backgrounds, native_matrix

    energies, cancer_means = [], []
    components = {term: [] for term in ("reconstruction", "alignment")}
    for view in views:
        a, b = np.asarray(view["A"]), np.asarray(view["B"])
        slots_a = adapter.encode(x, a, batch_size=8)[0]
        slots_b = adapter.encode(x, b, batch_size=8, target=True)[0]
        matrices = native_matrix(adapter, slots_a, slots_b, x, a, b)
        own, same, other, means = backgrounds(matrices["native"], cancer, groups)
        energies.append(np.stack([own, same, other], axis=1))
        cancer_means.append(means)
        for term, draws in components.items():
            draws.append(np.stack(backgrounds(matrices[term], cancer, groups)[:3], axis=1))
        print(f"patient_matching draw {view['draw'] + 1}/{len(views)}", flush=True)
    return np.asarray(energies), np.asarray(cancer_means), {term: np.asarray(draws) for term, draws in components.items()}


def matching_metrics(energies, cancer, groups):
    from fdx_axis_study.extended_probes.pan_cancer_probe4 import summarize

    means = energies.mean(axis=0)
    ordering, overall, _, _ = summarize(energies[:, :, 0], energies[:, :, 1], energies[:, :, 2], cancer)
    ordering_by_cancer = {r["cancer"]: r for r in ordering}
    rates = ("full_order_rate", "own_vs_same_rate")
    cancer_summary = []
    for group in groups:
        own, same, other = means[cancer == group].mean(0)
        cancer_summary.append(dict(cancer=group, patients=int((cancer == group).sum()),
                                   self_energy=float(own), same_cancer_energy=float(same), other_cancer_energy=float(other),
                                   patient_gap=float(same - own), cancer_gap=float(other - same),
                                   **{rate: ordering_by_cancer[group][rate] for rate in rates}))
    summary = [row("patient_matching", metric, np.mean([c[metric] for c in cancer_summary]),
                   cohort="balanced_pan_cancer", patients=len(cancer), cancers=len(groups)) for metric in MATCH_METRICS]
    summary.extend(row("patient_matching", rate, overall[rate], cohort="balanced_pan_cancer", patients=len(cancer),
                       cancers=len(groups)) for rate in rates)
    return means, summary, cancer_summary


def patient_matching(adapter, data, output):
    x, _, cancer = matched_pan(data)
    protocol = read_json(data[f"{MATCHING}/protocol.json"])
    groups, views = protocol["cancers"], protocol["masks"]
    if groups != sorted(set(cancer)) or protocol["patients"] != len(cancer):
        raise ValueError("Matching protocol differs from the frozen patient roster")
    n_context = int(0.7 * x.shape[1])
    check_views(views, x.shape[1], (n_context, x.shape[1] - n_context))
    energies, references, components = matching_arrays(adapter, x, cancer, groups, views)
    means, summary, cancer_summary = matching_metrics(energies, cancer, groups)
    np.savez_compressed(output / "energies.npz", per_draw=energies, reference_cancer_means=references, mean_energies=means,
                        **components)
    write_json(output / "summary.json", summary)
    write_json(output / "cancer_summary.json", cancer_summary)


def pathway_recovery(adapter, data, output):
    from fdx_axis_study.extended_probes.pan_cancer_probe3 import fit_recovery

    x, _, _ = panel(data, RECOVERY, PAN_COUNTS)
    pathways = read_json(data[f"{RECOVERY}/pathways.json"])
    splits = read_json(data[f"{RECOVERY}/splits.json"])
    if sorted(i for key in ("fit", "tune", "test") for i in splits[key]) != list(range(len(x))):
        raise ValueError("The recovery splits do not partition the frozen panel")
    slots, _, _ = adapter.encode(x, pathways["visible_context"], batch_size=8)
    features = slots.astype(np.float64).mean(1)
    with np.load(data[f"{RECOVERY}/targets.npz"], allow_pickle=False) as arrays:
        targets = arrays["raw_ssgsea"]
    if targets.shape != (len(features), len(pathways["names"])):
        raise ValueError("Unexpected ssGSEA target shape")
    scores = fit_recovery(features, targets, splits)
    if not np.isfinite(scores["r2"]).all():
        raise ValueError("Undefined pathway recovery")
    np.savez_compressed(output / "scores.npz", features=features, **scores)
    write_json(output / "summary.json", [row("pathway_recovery", "median_r2", np.median(scores["r2"]),
               cohort="balanced_pan_cancer", representation="pooled_pma", pathways=len(pathways["names"]))])
    save_rows(output / "pathways.csv.gz", [dict(pathway=n, r2=float(r), alpha=float(a))
              for n, r, a in zip(pathways["names"], scores["r2"], scores["alpha"])])


def patient_retrieval(adapter, data, output):
    from fdx_axis_study.extended_probes.models import readouts
    from fdx_axis_study.extended_probes.retrieval import retrieval_statistics

    x, patients, cancer = panel(data, RETRIEVAL, (1093, 516))
    views = read_json(data[f"{RETRIEVAL}/retrieval_views.json"])
    check_views(views, x.shape[1], (1000, 1000))
    encodings = [[adapter.encode(x, view[side], batch_size=8) for side in ("A", "B")] for view in views]
    summary, patient_scores = [], []
    with np.load(data[f"{RETRIEVAL}/bootstrap.npz"], allow_pickle=False) as weights:
        for cohort in ("LUAD", "BRCA"):
            ids = np.flatnonzero(cancer == cohort)
            by_name, degenerate = {}, {}
            for a, b in encodings:
                left, right = [readouts(encoding[0][ids], encoding[1][ids]) for encoding in (a, b)]
                for name in left:
                    metrics, values, flat = retrieval_statistics(left[name], right[name])
                    by_name.setdefault(name, []).append(values)
                    degenerate[name] = degenerate.get(name, False) or flat
            w = weights[cohort].astype(np.float64)
            for name, draws in by_name.items():
                values = np.mean(draws, axis=0)
                lo, hi = np.quantile((w @ values) / w.sum(1)[:, None], [0.025, 0.975], axis=0)
                for i, metric in enumerate(metrics):
                    summary.append(row("patient_retrieval", metric, values[:, i].mean(), float(lo[i]), float(hi[i]),
                                       cohort=cohort, readout=name, n=len(ids), degenerate=degenerate[name],
                                       chance=1 / len(ids) if metric == "top1" else None))
                patient_scores.extend(dict(cohort=cohort, patient=patients[i]["patient"], readout=name,
                                           **dict(zip(metrics, map(float, values[j])))) for j, i in enumerate(ids))
    write_json(output / "summary.json", summary)
    save_rows(output / "patient_scores.csv.gz", patient_scores)


def score_probe(probe, adapter, data, output):
    methods = (pathway_neighbors, patient_matching, pathway_recovery, patient_retrieval)
    with torch.inference_mode(), threadpool_limits(limits=4):
        {method.__name__: method for method in methods}[probe](adapter, data, output)
