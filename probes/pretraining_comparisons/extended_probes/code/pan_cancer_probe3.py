"""Pan-cancer raw ssGSEA recovery using the pinned colleague functions.

This separate revision reuses the fixed Probe 1 cohort and existing 70% context.
Only the requested raw-target PMA64 recovery is fitted; no null or localisation
scores are imputed from the earlier LUAD/BRCA experiments.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import hashlib
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .common import (HERE, ROOT, REPO, BIO, DATA, atomic_json, atomic_npz,
                     checked, digest, locked, read_json, registry, sha256,
                     verify, write_csv)
from .colleague import (fixed_context, load_pinned_programs, r2_by_column,
                        ridge_per_target, ssgsea_enrichment)
from .models import construct, readouts

OUT = HERE / "pan_cancer_probe3"
SEED = 20261016
ALPHAS = [.1, 1., 10., 100., 1000.]


def split_patients(patients, seed=SEED):
    """One sequential stream, sorted cancers, 19/6/7 patients in each cancer."""
    labels = np.asarray([p["cancer"] for p in patients])
    rng = np.random.default_rng(seed)
    groups = {k: [] for k in ["fit", "tune", "test"]}
    per_cancer = {}
    for cancer in sorted(set(labels)):
        ids = rng.permutation(np.flatnonzero(labels == cancer))
        n_fit, n_tune = int(.6 * len(ids)), int(.2 * len(ids))
        parts = dict(fit=ids[:n_fit], tune=ids[n_fit:n_fit+n_tune], test=ids[n_fit+n_tune:])
        for key, values in parts.items():
            groups[key].extend(values.tolist())
        per_cancer[cancer] = {k: len(v) for k, v in parts.items()}
    flat = [i for values in groups.values() for i in values]
    if sorted(flat) != list(range(len(patients))):
        raise ValueError("Patient splits overlap or omit patients.")
    return dict(**groups, per_cancer=per_cancer, seed=seed)


def fit_recovery(features, raw_labels, splits):
    """Colleague's FP64 ridge, tune-only alpha choice, fit+tune refit."""
    fit, tune, test = [np.asarray(splits[k], dtype=np.int64) for k in ["fit", "tune", "test"]]
    train = np.concatenate([fit, tune])
    mean, std = raw_labels[train].mean(0), raw_labels[train].std(0)
    labels = (raw_labels - mean) / np.where(std > 1e-12, std, 1.)
    prediction, alpha = ridge_per_target(features[fit], features[tune], features[test],
                                         labels[fit], labels[tune], ALPHAS)
    r2 = r2_by_column(labels[test], prediction)
    return dict(r2=r2, alpha=alpha, prediction=prediction,
                target_mean=mean, target_std=std)


def prepare():
    verify()
    OUT.mkdir(exist_ok=True)
    if (OUT / "prepared.json").exists():
        verify_prepared()
        print(dict(phase="already_prepared"), flush=True)
        return
    source = ROOT / "prepared"
    receipt = read_json(source / "receipt.json")
    source_names = ["pan_cancer_patients.json", "pan_cancer_indices.npy", "patients.json", "model_input.npy", "gene_names.txt"]
    for name in source_names:
        checked(source / name, receipt["files"][name])
    patients = read_json(source / "pan_cancer_patients.json")
    indices = np.load(source / "pan_cancer_indices.npy", allow_pickle=False)
    union_patients = read_json(source / "patients.json")
    counts = Counter(p["cancer"] for p in patients)
    if len(patients) != 1056 or len({p["patient"] for p in patients}) != 1056 or len(counts) != 33 or set(counts.values()) != {32}:
        raise ValueError("Expected exactly the frozen 32 × 33 unique-patient cohort.")
    for p, i in zip(patients, indices):
        if p["union_row"] != int(i) or any(p[k] != union_patients[int(i)][k] for k in ["patient", "cancer", "source_row"]):
            raise ValueError("The original patient/source-row mapping changed.")
    genes = (DATA / "gene_names.txt").read_text().splitlines()
    if len(genes) != 19205 or genes != (source / "gene_names.txt").read_text().splitlines():
        raise ValueError("The canonical gene order differs.")
    pathways, _, _, _ = load_pinned_programs(BIO / "prepared/programs.npz", BIO / "prepared/programs.json",
                                             DATA / "gene_names.txt", genes, ["reactome"], 15, 500)
    names = list(pathways)
    members = [pathways[n] for n in names]
    if len(names) != 835:
        raise ValueError("Expected the same 835 pinned Reactome pathways.")
    union = np.unique(np.concatenate(members))
    context = fixed_context(len(genes), union, [], int(.7 * len(genes)), np.random.default_rng(SEED + 2027))
    for cancer in ["LUAD", "BRCA"]:
        old = read_json(HERE / "ssgsea_prepared" / cancer / "ssgsea_sets.json")
        np.testing.assert_array_equal(context, old["contexts"]["visible"])
    quality_path = REPO / "fdx_tcga_probes/prepared/data_quality.json"
    quality = read_json(quality_path)
    expression = Path(quality["expression_path"])
    raw = np.empty((len(patients), len(genes)), np.float32)
    wanted = {p["source_row"]: i for i, p in enumerate(patients)}
    found, first, h = set(), {}, hashlib.sha256()
    from ..prepare import patient_id
    with expression.open("rb") as stream:
        line = next(stream); h.update(line)
        header = next(csv.reader([line.decode()]))
        pid_col, cancer_col = header.index("Unnamed: 0"), header.index("cancer")
        columns = [header.index(g) for g in genes]
        for row, line in enumerate(stream):
            h.update(line)
            metadata = next(csv.reader([b",".join(line.split(b",", 3)[:3]).decode()]))
            pid = patient_id(metadata[pid_col])
            first.setdefault(pid, row)
            if row not in wanted:
                continue
            i = wanted[row]
            if pid != patients[i]["patient"] or metadata[cancer_col] != patients[i]["cancer"] or first[pid] != row:
                raise ValueError("Expression row is not the pinned patient's first source row.")
            values = next(csv.reader([line.decode()]))
            values = np.asarray([float(values[j]) for j in columns], np.float32)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Invalid raw expression.")
            raw[i] = np.log1p(values); found.add(i)
    if h.hexdigest() != quality["expression_sha256"] or len(found) != 1056:
        raise ValueError("Source expression fingerprint or patient coverage differs.")
    standardization = read_json(DATA / "preprocessing.json")["standardization"]
    model_input = ((raw.astype(np.float64) - np.asarray(standardization["mean"])) / np.asarray(standardization["std"])).astype(np.float32)
    original = np.load(source / "model_input.npy", mmap_mode="r")[indices]
    np.testing.assert_array_equal(model_input, original)
    with threadpool_limits(limits=4):
        labels = ssgsea_enrichment(raw, members, alpha=.25)
    if labels.shape != (1056, 835) or not np.isfinite(labels).all():
        raise ValueError("Invalid ssGSEA target matrix.")
    splits = split_patients(patients)
    np.save(OUT / "model_input.npy", model_input, allow_pickle=False)
    np.save(OUT / "raw_log1p.npy", raw, allow_pickle=False)
    atomic_npz(OUT / "targets.npz", raw_ssgsea=labels)
    atomic_json(OUT / "patients.json", patients)
    atomic_json(OUT / "splits.json", splits)
    atomic_json(OUT / "pathways.json", dict(collection="Reactome", names=names, members=[m.tolist() for m in members], visible_context=context.tolist()))
    assets = [source / n for n in source_names] + [source / "receipt.json", quality_path, DATA / "preprocessing.json",
              DATA / "gene_names.txt", BIO / "prepared/programs.npz", BIO / "prepared/programs.json",
              HERE / "registry.json", HERE / "models.py", HERE / "colleague.py", HERE / "protocol.json"]
    protocol = dict(schema="pan_cancer_raw_ssgsea_recovery_v1", patients=1056, cancers=33, patients_per_cancer=32,
                    cohort_seed=20261012, split_seed=SEED, context_seed=SEED+2027, training_seeds=[0], checkpoints=84,
                    fit_patients=len(splits["fit"]), tune_patients=len(splits["tune"]), test_patients=len(splits["test"]),
                    per_cancer_split=dict(fit=19, tune=6, test=7), alphas=ALPHAS, pathways=835, readout="mean64",
                    labels="raw", context_genes=len(context), visible_pathway_union_genes=len(union), ssgsea_alpha=.25,
                    aggregation="One pooled pan-cancer ridge per pathway; equal cancer counts in every split; median pooled test R2 across pathways. Not a mean of within-cancer R2.",
                    interpretation="May reflect between-cancer and within-cancer expression variation; raw recovery, not matched-null specificity or independent downstream validation.",
                    raw_expression_source=dict(path=str(expression), sha256=h.hexdigest(), first_source_row_verified=True),
                    method_code_sha256=sha256(Path(__file__)), source_sha256={str(p.relative_to(REPO)):sha256(p) for p in assets})
    protocol["compatible_prior_signatures"] = ["4f8ec7daca997d8295a0962f8c03870501a810fbb8e5a5103256e3d6b7e94928"]
    protocol["signature"] = digest(protocol)
    atomic_json(OUT / "protocol.json", protocol)
    files = ["model_input.npy", "raw_log1p.npy", "targets.npz", "patients.json", "splits.json", "pathways.json"]
    atomic_json(OUT / "prepared.json", dict(protocol_sha256=sha256(OUT / "protocol.json"), files={n:sha256(OUT / n) for n in files}))
    print(dict(phase="prepared", patients=1056, cancers=33, fit=627, tune=198, test=231), flush=True)


def verify_prepared():
    p = read_json(OUT / "protocol.json")
    if sha256(Path(__file__)) != p["method_code_sha256"]:
        raise ValueError("The frozen pan-cancer recovery method changed.")
    r = read_json(OUT / "prepared.json")
    checked(OUT / "protocol.json", r["protocol_sha256"])
    for name, checksum in r["files"].items(): checked(OUT / name, checksum)
    for name, checksum in p["source_sha256"].items(): checked(REPO / name, checksum)
    return p


def status(index, **values):
    data = dict(time=time.time(), worker=index, job=os.environ.get("SLURM_JOB_ID"), **values)
    atomic_json(OUT / "status" / f"worker_{index}.json", data)
    print(data, flush=True)


def cached(folder):
    r = read_json(folder / "done.json")
    for name, checksum in r["files"].items(): checked(folder / name, checksum)
    return r


def checkpoint(record, protocol, index):
    logical = OUT / "results" / record["arm"] / f"step_{record['step']:06d}.json"
    if logical.exists():
        result = read_json(logical)
        if result["protocol_signature"] not in (protocol["signature"], *protocol.get("compatible_prior_signatures", [])) or result["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("A logical checkpoint changed.")
        cached(Path(result["cache"]))
        return
    started = time.monotonic()
    status(index, phase="loading", arm=record["arm"], step=record["step"])
    adapter = construct(record, "cuda")
    fingerprint = adapter.fingerprint()
    key = digest(dict(protocol=protocol["signature"], encoder=fingerprint))
    folder = OUT / "cache" / key
    with locked(folder / "evaluation.lock"):
        if not (folder / "done.json").exists():
            x = np.load(OUT / "model_input.npy", mmap_mode="r")
            context = read_json(OUT / "pathways.json")["visible_context"]
            status(index, phase="encoding", arm=record["arm"], step=record["step"])
            slots, _, _ = adapter.encode(x, context, batch_size=8)
            features = readouts(slots)["mean64"]
            if features.shape != (1056, 64) or not np.isfinite(features).all():
                raise ValueError("Invalid pooled representation.")
            with np.load(OUT / "targets.npz") as values:
                y = values["raw_ssgsea"]
            splits = read_json(OUT / "splits.json")
            status(index, phase="ridge", arm=record["arm"], step=record["step"])
            with threadpool_limits(limits=4):
                scores = fit_recovery(features, y, splits)
            if adapter.fingerprint() != fingerprint:
                raise ValueError("Frozen encoder changed during inference.")
            atomic_npz(folder / "scores.npz", features=features, **scores)
            atomic_json(folder / "done.json", dict(protocol_signature=protocol["signature"], encoder_fingerprint=fingerprint,
                        files={"scores.npz":sha256(folder / "scores.npz")}, elapsed_seconds=time.monotonic()-started))
        receipt = cached(folder)
    atomic_json(logical, dict(arm=record["arm"], step=record["step"], seed=0, checkpoint_sha256=record["checkpoint_sha256"],
                protocol_signature=protocol["signature"], cache=str(folder), result_sha256=sha256(folder / "done.json")))
    status(index, phase="checkpoint_complete", arm=record["arm"], step=record["step"], elapsed_seconds=time.monotonic()-started)
    del adapter
    gc.collect(); torch.cuda.empty_cache()


def worker(index, workers):
    protocol = verify_prepared()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available(): raise RuntimeError("An allocated GPU is required.")
    try:
        for record in registry()[index::workers]: checkpoint(record, protocol, index)
        status(index, phase="worker_complete")
    except Exception:
        status(index, phase="failed", error=traceback.format_exc()); raise


def collect():
    protocol = verify_prepared()
    splits = read_json(OUT / "splits.json")
    pathways = read_json(OUT / "pathways.json")
    with np.load(OUT / "targets.npz") as source: y = source["raw_ssgsea"]
    rows, pathway_rows, evidence = [], [], []
    for record in registry():
        path = OUT / "results" / record["arm"] / f"step_{record['step']:06d}.json"
        logical = read_json(path)
        if logical["protocol_signature"] not in (protocol["signature"], *protocol.get("compatible_prior_signatures", [])) or logical["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Checkpoint provenance mismatch.")
        folder = Path(logical["cache"])
        checked(folder / "done.json", logical["result_sha256"])
        cached(folder)
        with np.load(folder / "scores.npz") as data:
            target = (y[splits["test"]] - data["target_mean"]) / np.where(data["target_std"] > 1e-12, data["target_std"], 1.)
            check = r2_by_column(target, data["prediction"])
            np.testing.assert_allclose(check, data["r2"], rtol=1e-12, atol=1e-12, equal_nan=True)
            finite = np.isfinite(check)
            if check.shape != (835,) or finite.sum() != 835 or not np.isin(data["alpha"], ALPHAS).all():
                raise ValueError("Incomplete pathway recovery.")
            identity = dict(arm=record["arm"], step=record["step"], seed=0, cohort="balanced_pan_cancer", readout="mean64", labels="raw")
            rows.append(dict(**identity, patients=1056, cancers=33, fit_patients=627, tune_patients=198, test_patients=231,
                             pathways=835, finite_pathways=int(finite.sum()), median_r2=float(np.median(check[finite]))))
            for i, name in enumerate(pathways["names"]):
                pathway_rows.append(dict(**identity, pathway=name, n_genes=len(pathways["members"][i]), r2=float(check[i]), alpha=float(data["alpha"][i])))
        evidence.append(dict(arm=record["arm"], step=record["step"], result=str(path), result_sha256=sha256(path),
                             cache=str(folder), receipt_sha256=sha256(folder / "done.json")))
    if len(rows) != 84 or len(pathway_rows) != 70140:
        raise ValueError("Incomplete model/checkpoint/pathway coverage.")
    write_csv(OUT / "summary.csv", rows)
    write_csv(OUT / "pathway_scores.csv.gz", pathway_rows)
    atomic_json(OUT / "evidence_index.json", evidence)
    files = ["summary.csv", "pathway_scores.csv.gz", "evidence_index.json"]
    atomic_json(OUT / "complete.json", dict(protocol_signature=protocol["signature"], files={n:sha256(OUT / n) for n in files},
                validation=dict(models=14, checkpoints=84, cancers=33, unique_patients=1056, pathways_per_checkpoint=835,
                                pathway_checkpoint_scores=70140, predictions_reproduce_r2=True, equal_cancer_counts_in_each_split=True,
                                frozen_encoders=True, no_pretraining=True, pooled_not_within_cancer_r2=True)))
    print(dict(phase="collected", checkpoints=84, pathway_scores=70140), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "worker", "collect"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "prepare": prepare()
    elif args.command == "worker": worker(args.index, args.workers)
    else: collect()


if __name__ == "__main__": main()
