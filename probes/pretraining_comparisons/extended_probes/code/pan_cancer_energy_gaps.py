"""Derive the reference image's two energy panels from completed pan-cancer P4."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import numpy as np

from .common import HERE, REPO, atomic_json, checked, read_json, registry, sha256, write_csv

SOURCE = HERE / "pan_cancer_probe4"
OUT = HERE / "pan_cancer_energy_gaps"


def build():
    complete = read_json(SOURCE / "complete.json")
    for name, checksum in complete["files"].items(): checked(SOURCE / name, checksum)
    with (SOURCE / "per_cancer.csv").open() as stream: rows = list(csv.DictReader(stream))
    with gzip.open(SOURCE / "patient_scores.csv.gz", "rt") as stream: patients = list(csv.DictReader(stream))
    groups = defaultdict(list)
    patient_groups = defaultdict(list)
    for row in rows: groups[row["arm"], int(row["step"])].append(row)
    for row in patients: patient_groups[row["arm"], int(row["step"]), row["cancer"]].append(row)
    expected = {(r["arm"], r["step"]) for r in registry()}
    if len(rows) != 2772 or len(patients) != 88704 or set(groups) != expected:
        raise ValueError("Incomplete saved pan-cancer energies.")
    summaries, cancers = [], []
    for (arm, step), values in groups.items():
        if len(values) != 33 or len({r["cancer"] for r in values}) != 33:
            raise ValueError("Each checkpoint needs all 33 cancers.")
        current = []
        for r in values:
            if r["patients"] != "32" or r["seed"] != "0": raise ValueError("Unexpected cohort or seed.")
            p = patient_groups[arm, step, r["cancer"]]
            if len(p) != 32 or len({x["patient"] for x in p}) != 32:
                raise ValueError("Patient backgrounds changed.")
            means = [float(r[f"mean_{k}_energy"]) for k in ["self", "same", "other"]]
            independent = [np.mean([float(x[f"{k}_energy"]) for x in p]) for k in ["self", "same", "other"]]
            np.testing.assert_allclose(means, independent, atol=1e-12, rtol=1e-12)
            own, same, other = means
            row = dict(arm=arm, step=step, seed=0, cancer=r["cancer"], patients=32, energy_family=r["energy_family"],
                       self_energy=own, same_cancer_energy=same, other_cancer_energy=other,
                       patient_gap=same-own, cancer_gap=other-same)
            cancers.append(row); current.append(row)
        identity = dict(arm=arm, step=step, seed=0, cancer="balanced_pan_cancer", patients=1056, cancers=33,
                        energy_family=values[0]["energy_family"])
        fields = ["self_energy", "same_cancer_energy", "other_cancer_energy", "patient_gap", "cancer_gap"]
        summary = dict(**identity, **{k:float(np.mean([r[k] for r in current])) for k in fields})
        np.testing.assert_allclose(summary["same_cancer_energy"]-summary["self_energy"], summary["patient_gap"], atol=1e-12)
        np.testing.assert_allclose(summary["other_cancer_energy"]-summary["same_cancer_energy"], summary["cancer_gap"], atol=1e-12)
        summaries.append(summary)
    write_csv(OUT / "summary.csv", summaries)
    write_csv(OUT / "per_cancer.csv", cancers)
    assets = [SOURCE / n for n in complete["files"]] + [SOURCE / "complete.json", SOURCE / "protocol.json",
             HERE / "docs/probe_04_pan_cancer_energy_gaps.md"]
    atomic_json(OUT / "complete.json", dict(files={n:sha256(OUT / n) for n in ["summary.csv", "per_cancer.csv"]},
                source_sha256={str(p.relative_to(REPO)):sha256(p) for p in assets}, method_code_sha256=sha256(Path(__file__)),
                definitions=dict(patient_gap="same_cancer_energy - self_energy", cancer_gap="other_cancer_energy - same_cancer_energy"),
                validation=dict(checkpoints=84, cancers=33, cancer_checkpoint_rows=2772, patient_checkpoint_rows=88704,
                                independently_verified_against_patient_energies=True, equal_cancer_weighting=True,
                                five_energy_and_gap_means_verified=True, no_new_inference=True)))
    print(dict(phase="energy_gaps_derived", checkpoints=84, cancers=33), flush=True)


if __name__ == "__main__": build()
