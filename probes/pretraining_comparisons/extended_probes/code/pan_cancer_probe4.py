"""Frozen native-energy matching on the existing balanced 33-cancer cohort.

The scientific extension is isolated from all earlier result caches. Full
reference matrices are evaluated efficiently from frozen decoder outputs;
per-anchor, per-draw cancer means retain everything used by the reported
ordering statistic. No training or supervised fitting takes place.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .common import (HERE, ROOT, REPO, atomic_json, atomic_npz, checked, digest,
                     locked, read_json, registry, sha256, verify, write_csv)
from .models import construct


OUT = HERE / "pan_cancer_probe4"
MASK_SEED = 20261017
GENES = 19205
DRAWS = 5


def prepare():
    verify()
    OUT.mkdir(exist_ok=True)
    source = ROOT / "prepared"
    receipt = read_json(source / "receipt.json")
    names = ["model_input.npy", "pan_cancer_indices.npy", "pan_cancer_patients.json", "patients.json", "gene_names.txt"]
    for name in names:
        checked(source / name, receipt["files"][name])
    patients = read_json(source / "pan_cancer_patients.json")
    indices = np.load(source / "pan_cancer_indices.npy", allow_pickle=False)
    union = read_json(source / "patients.json")
    if len(patients) != 1056 or len({r["patient"] for r in patients}) != 1056:
        raise ValueError("Expected the original 1,056 unique pan-cancer patients.")
    counts = Counter(r["cancer"] for r in patients)
    if len(counts) != 33 or set(counts.values()) != {32}:
        raise ValueError("Expected exactly 32 patients in each of 33 cancers.")
    for i, (p, source_index) in enumerate(zip(patients, indices)):
        if p["union_row"] != int(source_index) or any(p[k] != union[int(source_index)][k] for k in ["patient", "cancer", "source_row"]):
            raise ValueError("The balanced cohort mapping changed.")
        p["pan_index"] = i
    rng = np.random.default_rng(MASK_SEED)
    masks = []
    for draw in range(DRAWS):
        order = rng.permutation(GENES)
        a, b = np.sort(order[:int(.7 * GENES)]), np.sort(order[int(.7 * GENES):])
        masks.append(dict(draw=draw, A=a.tolist(), B=b.tolist()))
    value = dict(schema="pan_cancer_native_ordering_v1", patients=1056, cancers=sorted(counts), patients_per_cancer=32,
                 cohort_seed=20261012, mask_seed=MASK_SEED, masks=masks, training_seeds=[0], checkpoints=84,
                 same_cancer_background="All 31 other selected patients, excluding the anchor itself.",
                 other_cancer_background="Mean within each of the other 32 cancers, then equal mean across those cancers.",
                 aggregation="Average raw native energy over five shared masks, then apply strict self < same < other; mean patients within cancer, then mean 33 cancers.",
                 precision="FP32 frozen inference and heads; FP64 pairwise MSE reductions; TF32 and autocast off.",
                 uncertainty="Point estimates for training seed 0; no assumed chance baseline.",
                 differences_from_previous="All 33 cancers; 32 existing patients/cancer; five common masks; all selected reference patients instead of sampled donors.",
                 method_code_sha256=sha256(Path(__file__)),
                 source_sha256={str((source / n).relative_to(REPO)): receipt["files"][n] for n in names})
    for path in [source / "receipt.json", HERE / "registry.json", HERE / "models.py", HERE / "protocol.json", ROOT / "science_protocol.json"]:
        value["source_sha256"][str(path.relative_to(REPO))] = sha256(path)
    value["compatible_prior_signatures"] = ["9bbd56a56c8d1374e7107898017537cad62de79cd289df5ca9cffd2709c1ccc4"]
    value["signature"] = digest(value)
    if (OUT / "protocol.json").exists():
        if read_json(OUT / "protocol.json") != value:
            raise ValueError("The pan-cancer protocol has already been frozen differently.")
    else:
        x = np.load(source / "model_input.npy", mmap_mode="r")[indices]
        if x.shape != (1056, GENES) or not np.isfinite(x).all():
            raise ValueError("Invalid frozen pan-cancer model input.")
        np.save(OUT / "model_input.npy", x, allow_pickle=False)
        atomic_json(OUT / "patients.json", patients)
        atomic_json(OUT / "protocol.json", value)
        atomic_json(OUT / "prepared.json", dict(protocol_sha256=sha256(OUT / "protocol.json"),
                    files={n: sha256(OUT / n) for n in ["model_input.npy", "patients.json"]}))
    print(dict(phase="prepared", patients=1056, cancers=33, coad_cms_unlabelled=sum(
        p["cancer"] == "COAD" and p["cms"] not in ["CMS1", "CMS2", "CMS3", "CMS4"] for p in patients)), flush=True)
    return value


def verify_prepared():
    protocol = read_json(OUT / "protocol.json")
    if protocol["method_code_sha256"] != sha256(Path(__file__)):
        raise ValueError("The running pan-cancer method changed after freezing.")
    receipt = read_json(OUT / "prepared.json")
    checked(OUT / "protocol.json", receipt["protocol_sha256"])
    for name, checksum in receipt["files"].items():
        checked(OUT / name, checksum)
    for name, checksum in protocol["source_sha256"].items():
        checked(REPO / name, checksum)
    return protocol


def pairwise_mse(a, b, device="cpu"):
    """Exact squared-distance identity in FP64, centered to reduce cancellation."""
    a = torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)
    b = torch.as_tensor(np.asarray(b), dtype=torch.float64, device=device)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Invalid pairwise MSE dimensions.")
    center = .5 * (a.mean(0) + b.mean(0))
    a, b = a - center, b - center
    distance = a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2 * (a @ b.T)
    if not torch.isfinite(distance).all() or distance.min().item() < -1e-8:
        raise ValueError("Invalid native pairwise squared distances.")
    return (distance.clamp_min_(0) / a.shape[1]).cpu().numpy()


@torch.inference_mode()
def native_matrix(adapter, slots_a, slots_b, x, ids_a, ids_b, batch_size=8):
    """Same active native terms as Adapter.energy; all anchors versus all references."""
    m = adapter.model
    other = getattr(m, "target_backbone", None)
    other = other if other is not None else adapter.backbone
    a = torch.as_tensor(slots_a, dtype=torch.float32, device=adapter.device)
    b = torch.as_tensor(slots_b, dtype=torch.float32, device=adapter.device)
    n = len(x)
    reconstruction = np.zeros((n, n), np.float64)
    alignment = np.zeros_like(reconstruction)
    if adapter.loss != "jepa":
        def decoded(slots, ids, backbone):
            ids = torch.as_tensor(ids, dtype=torch.long, device=adapter.device)
            pieces = []
            for start in range(0, n, batch_size):
                current = slots[start:start + batch_size]
                pred = adapter.decode(current, ids[None].expand(len(current), -1), backbone)
                if not torch.isfinite(pred).all():
                    raise ValueError("Nonfinite native decoder output.")
                pieces.append(pred.cpu().numpy())
            return np.concatenate(pieces)
        predicted_b = decoded(a, ids_b, adapter.backbone)
        predicted_a = decoded(b, ids_a, other)
        reconstruction = .5 * (pairwise_mse(predicted_b, x[:, ids_b], adapter.device)
                               + pairwise_mse(x[:, ids_a], predicted_a, adapter.device))
    if adapter.loss != "expression":
        if adapter.alignment == "centroid":
            pa, pb = m.projector(a).cpu().numpy(), m.projector(b).cpu().numpy()
            alignment = .25 * pairwise_mse(pa.reshape(n, -1), pb.reshape(n, -1), adapter.device)
        else:
            pa = m.predictor(a).cpu().numpy()
            alignment = pairwise_mse(pa.reshape(n, -1), np.asarray(slots_b).reshape(n, -1), adapter.device)
    weights = getattr(m, "loss_config", dict(auxiliary_weight=1., pooled_weight=0.))
    native = float(weights["auxiliary_weight"]) * reconstruction + float(weights["pooled_weight"]) * alignment
    if not np.isfinite(native).all() or (native < 0).any():
        raise ValueError("Invalid native energy matrix.")
    return dict(native=native, reconstruction=reconstruction, alignment=alignment)


def backgrounds(matrix, labels, cancers):
    """Self, same-cancer and cancer-balanced other-cancer backgrounds."""
    labels = np.asarray(labels)
    self_energy = np.diag(matrix).copy()
    cancer_means = np.column_stack([matrix[:, labels == cancer].mean(1) for cancer in cancers])
    lookup = {c: j for j, c in enumerate(cancers)}
    columns = np.asarray([lookup[c] for c in labels])
    n_same = np.asarray([np.sum(labels == c) for c in labels])
    if (n_same < 2).any():
        raise ValueError("Each cancer needs another patient for its background.")
    same_energy = (cancer_means[np.arange(len(labels)), columns] * n_same - self_energy) / (n_same - 1)
    other_energy = (cancer_means.sum(1) - cancer_means[np.arange(len(labels)), columns]) / (len(cancers) - 1)
    return self_energy, same_energy, other_energy, cancer_means


def summarize(self_energy, same_energy, other_energy, labels):
    self_energy, same_energy, other_energy = [np.asarray(v, np.float64) for v in (self_energy, same_energy, other_energy)]
    if self_energy.ndim == 2:
        self_energy, same_energy, other_energy = [v.mean(0) for v in (self_energy, same_energy, other_energy)]
    ordered = (self_energy < same_energy) & (same_energy < other_energy)
    same_win = self_energy < same_energy
    labels = np.asarray(labels)
    rows = []
    for c in sorted(set(labels)):
        selected = labels == c
        rows.append(dict(cancer=c, patients=int(selected.sum()), full_order_rate=float(ordered[selected].mean()),
                         own_vs_same_rate=float(same_win[selected].mean()),
                         mean_self_energy=float(self_energy[selected].mean()), mean_same_energy=float(same_energy[selected].mean()),
                         mean_other_energy=float(other_energy[selected].mean())))
    overall = dict(cancer="balanced_pan_cancer", patients=len(labels), cancers=len(rows),
                   full_order_rate=float(np.mean([r["full_order_rate"] for r in rows])),
                   own_vs_same_rate=float(np.mean([r["own_vs_same_rate"] for r in rows])))
    return rows, overall, ordered, (self_energy, same_energy, other_energy)


def status(worker_index, **values):
    value = dict(time=time.time(), worker=worker_index, job=os.environ.get("SLURM_JOB_ID"), **values)
    atomic_json(OUT / "status" / f"worker_{worker_index}.json", value)
    print(value, flush=True)


def checkpoint(record, protocol, worker_index=0, device="cuda"):
    logical = OUT / "results" / record["arm"] / f"step_{record['step']:06d}.json"
    if logical.exists():
        prior = read_json(logical)
        if prior["protocol_signature"] not in (protocol["signature"], *protocol.get("compatible_prior_signatures", [])) or prior["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Stale logical checkpoint result.")
        cached(prior["cache"])
        return prior
    started = time.monotonic()
    status(worker_index, phase="loading", arm=record["arm"], step=record["step"])
    adapter = construct(record, device)
    fingerprint = adapter.fingerprint(full=True)
    key = digest(dict(protocol=protocol["signature"], model=fingerprint))
    folder = OUT / "cache" / key
    with locked(folder / "evaluation.lock"):
        if not (folder / "done.json").exists():
            x = np.load(OUT / "model_input.npy", mmap_mode="r")
            patients = read_json(OUT / "patients.json")
            labels = np.asarray([r["cancer"] for r in patients])
            self_draws, same_draws, other_draws, cancer_draws = [], [], [], []
            components = {term: [] for term in ["reconstruction", "alignment"]}
            for mask in protocol["masks"]:
                ids_a, ids_b = np.asarray(mask["A"]), np.asarray(mask["B"])
                status(worker_index, phase="encoding", arm=record["arm"], step=record["step"], draw=mask["draw"])
                slots_a = adapter.encode(x, ids_a, batch_size=8)[0]
                slots_b = adapter.encode(x, ids_b, batch_size=8, target=True)[0]
                status(worker_index, phase="energies", arm=record["arm"], step=record["step"], draw=mask["draw"])
                energies = native_matrix(adapter, slots_a, slots_b, x, ids_a, ids_b)
                own, same, other, cancer = backgrounds(energies["native"], labels, protocol["cancers"])
                self_draws.append(own); same_draws.append(same); other_draws.append(other); cancer_draws.append(cancer)
                for term in components:
                    a, b, c, _ = backgrounds(energies[term], labels, protocol["cancers"])
                    components[term].append(np.stack([a, b, c], axis=1))
                del energies
            values = dict(self_energy=np.asarray(self_draws), same_energy=np.asarray(same_draws),
                          other_energy=np.asarray(other_draws), reference_cancer_means=np.asarray(cancer_draws),
                          reconstruction=np.asarray(components["reconstruction"]), alignment=np.asarray(components["alignment"]))
            rows, overall, ordered, means = summarize(values["self_energy"], values["same_energy"], values["other_energy"], labels)
            atomic_npz(folder / "energies.npz", **values)
            atomic_json(folder / "summary.json", dict(per_cancer=rows, overall=overall))
            if adapter.fingerprint(full=True) != fingerprint:
                raise ValueError("Frozen inference changed model weights.")
            atomic_json(folder / "done.json", dict(protocol_signature=protocol["signature"], model_fingerprint=fingerprint,
                        energy_family=adapter.loss + "_" + adapter.alignment,
                        elapsed_seconds=time.monotonic() - started,
                        files={n: sha256(folder / n) for n in ["energies.npz", "summary.json"]}))
    result = cached(folder)
    logical_value = dict(arm=record["arm"], step=record["step"], seed=0, checkpoint_sha256=record["checkpoint_sha256"],
                         protocol_signature=protocol["signature"], cache=str(folder), result_sha256=sha256(folder / "done.json"),
                         elapsed_seconds=time.monotonic() - started, energy_family=result["energy_family"])
    atomic_json(logical, logical_value)
    del adapter
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    status(worker_index, phase="checkpoint_complete", arm=record["arm"], step=record["step"], seconds=logical_value["elapsed_seconds"])
    return logical_value


def cached(folder):
    folder = Path(folder)
    value = read_json(folder / "done.json")
    for name, checksum in value["files"].items():
        checked(folder / name, checksum)
    return value


def worker(index, workers=4):
    verify()
    protocol = verify_prepared()
    torch.set_num_threads(min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    records = registry()[index::workers]
    if not torch.cuda.is_available():
        raise RuntimeError("The pan-cancer inference worker requires its allocated GPU.")
    try:
        for record in records:
            checkpoint(record, protocol, index)
        status(index, phase="worker_complete", checkpoints=len(records))
    except Exception:
        status(index, phase="failed", error=traceback.format_exc())
        raise


def collect():
    protocol = verify_prepared()
    records = registry()
    patients = read_json(OUT / "patients.json")
    labels = np.asarray([p["cancer"] for p in patients])
    overall_rows, cancer_rows, patient_rows, evidence = [], [], [], []
    for record in records:
        path = OUT / "results" / record["arm"] / f"step_{record['step']:06d}.json"
        logical = read_json(path)
        if logical["protocol_signature"] not in (protocol["signature"], *protocol.get("compatible_prior_signatures", [])) or logical["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("An evaluated checkpoint differs from the registry.")
        folder = Path(logical["cache"])
        checked(folder / "done.json", logical["result_sha256"])
        receipt = cached(folder)
        with np.load(folder / "energies.npz") as values:
            if values["self_energy"].shape != (DRAWS, 1056) or values["reference_cancer_means"].shape != (DRAWS, 1056, 33):
                raise ValueError("Incomplete pan-cancer energy coverage.")
            rows, overall, ordered, means = summarize(values["self_energy"], values["same_energy"], values["other_energy"], labels)
        identity = dict(arm=record["arm"], step=record["step"], seed=0, energy_family=receipt["energy_family"])
        cancer_rows.extend([dict(identity, **row) for row in rows])
        overall_rows.append(dict(identity, **overall))
        for i, (p, outcome) in enumerate(zip(patients, ordered)):
            patient_rows.append(dict(identity, patient=p["patient"], cancer=p["cancer"], pan_index=i,
                                     full_order=int(outcome), self_energy=float(means[0][i]),
                                     same_energy=float(means[1][i]), other_energy=float(means[2][i])))
        evidence.append(dict(arm=record["arm"], step=record["step"], logical_result=str(path),
                             logical_sha256=sha256(path), cache=str(folder), receipt_sha256=sha256(folder / "done.json")))
    for rows, keys in [(overall_rows, ["arm"]), (cancer_rows, ["arm", "cancer"])]:
        baseline = {tuple(row[k] for k in keys): row["full_order_rate"] for row in rows if row["step"] == 0}
        for row in rows:
            row["change_from_initialization_pp"] = 100 * (row["full_order_rate"] - baseline[tuple(row[k] for k in keys)])
    if len(overall_rows) != 84 or len(cancer_rows) != 2772 or len(patient_rows) != 88704:
        raise ValueError("Unexpected final pan-cancer coverage.")
    for filename, rows in [("summary.csv", overall_rows), ("per_cancer.csv", cancer_rows), ("patient_scores.csv.gz", patient_rows)]:
        write_csv(OUT / filename, rows)
    atomic_json(OUT / "evidence_index.json", evidence)
    filenames = ["summary.csv", "per_cancer.csv", "patient_scores.csv.gz", "evidence_index.json"]
    atomic_json(OUT / "complete.json", dict(protocol_signature=protocol["signature"],
                files={n: sha256(OUT / n) for n in filenames},
                validation=dict(models=14, checkpoints=84, cancers=33, patients_per_cancer=32,
                                cancer_checkpoint_scores=2772, anchor_checkpoint_scores=88704,
                                equal_cancer_weighting=True, first_source_row_preserved=True,
                                no_cms_eligibility_filter=True, frozen_model_weights=True,
                                shared_masks_and_reference_cohort=True, no_pretraining=True)))
    print(dict(phase="collected", checkpoints=84, cancers=33, output=str(OUT)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "worker", "collect"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "worker":
        worker(args.index, args.workers)
    else:
        collect()


if __name__ == "__main__":
    main()

