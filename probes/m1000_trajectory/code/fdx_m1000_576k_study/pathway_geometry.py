"""Extract paired gene similarities for the pathway figure drafts."""

import argparse
import json

import numpy as np

from .plot_learned_biology import PATHWAYS, PREPARED, STUDY, probe_inputs


OUTPUT = STUDY / "exports/pathway_geometry.npz"
WNT_OUTPUT = STUDY / "exports/pathway_geometry_wnt.npz"
SELECTED = ("R-HSA-913531", "R-HSA-73894", "R-HSA-1474244")
SELECTED_WITH_WNT = (*SELECTED, "R-HSA-195721")
GROUP_LABELS = tuple(PATHWAYS[accession] for accession in SELECTED)
ANCHOR = "STAT1"
GENES_PER_GROUP = 20
PATIENTS_PER_CANCER = 4
SEED = 761


def choose_genes(reactome, accessions, rng):
    chosen = reactome[[accessions.index(accession) for accession in SELECTED]]
    overlap = chosen.sum(axis=0)
    pathway_genes = [
        np.sort(rng.choice(np.flatnonzero(row & (overlap == 1)), GENES_PER_GROUP, replace=False))
        for row in chosen
    ]
    background = np.sort(rng.choice(
        np.flatnonzero(reactome.any(axis=0) & (overlap == 0)), GENES_PER_GROUP, replace=False,
    ))
    return pathway_genes, np.concatenate([*pathway_genes, background])


def match_background(reactome, eligible, pathway_genes, expression, cancers):
    """Match each ordered pathway pair to a gene pair sharing the same anchor."""
    for cancer in np.unique(cancers):
        rows = cancers == cancer
        expression[rows] -= expression[rows].mean(axis=0)
    anchors = np.concatenate(pathway_genes)
    norms = np.linalg.norm(expression, axis=0)
    if np.any(norms[anchors] == 0):
        raise ValueError("A selected pathway gene has constant expression within cancers")
    variable = norms[eligible] > 0
    expression /= np.where(norms > 0, norms, 1)
    correlation = expression[:, anchors].T @ expression[:, eligible]
    reference = []
    mismatch = []
    for group_index, group in enumerate(pathway_genes):
        matches = []
        errors = []
        for gene_index, gene in enumerate(group):
            shares_pathway = reactome[reactome[:, gene]].any(axis=0)
            candidates = np.flatnonzero(variable & ~shares_pathway[eligible])
            targets = group[group != gene]
            row = correlation[GENES_PER_GROUP * group_index + gene_index]
            target_corr = row[np.searchsorted(eligible, targets)]
            error = np.abs(row[candidates, None] - target_corr)
            best = error.argmin(axis=0)
            matches.append(eligible[candidates[best]])
            errors.append(error[best, np.arange(len(targets))])
        reference.append(matches)
        mismatch.append(np.mean(errors))
    return np.array(reference), np.array(mismatch)


def extract(device):
    import torch
    from fdx_m1000_72k_study.common import full_precision, load_model as load_initial, npz
    from .common import load_model as load_best

    full_precision()
    rng = np.random.default_rng(SEED)
    folders, _ = probe_inputs()
    best_step = int(folders[1].parent.name.split("_")[-1])
    with np.load(PREPARED / "pathways.npz") as annotations:
        keep = annotations["collections"] == "Reactome"
        reactome = annotations["membership"][keep].astype(bool)
        accessions = [name.rsplit(":", 1)[1] for name in annotations["names"][keep]]
    eligible = np.flatnonzero(reactome.any(axis=0))
    genes = np.array((PREPARED / "gene_names.txt").read_text().splitlines())
    anchor = np.flatnonzero(genes == ANCHOR).item()
    anchor_group = reactome[accessions.index(SELECTED[0])]
    if not anchor_group[anchor]:
        raise ValueError(f"{ANCHOR} missing from {GROUP_LABELS[0]}")
    pathway_genes, displayed = choose_genes(reactome, accessions, rng)

    patients = json.loads((PREPARED / "patients.json").read_text())
    pan = np.load(PREPARED / "pan_cancer_indices.npy")
    cancers = np.array([patients[i]["cancer"] for i in pan])
    groups = [np.flatnonzero(cancers == cancer) for cancer in np.unique(cancers)]
    selected = np.concatenate([
        np.sort(rng.choice(group, PATIENTS_PER_CANCER, replace=False)) for group in groups
    ])
    profiles = np.load(PREPARED / "model_input.npy", mmap_mode="r")
    matched, mismatch = match_background(
        reactome, eligible, pathway_genes, profiles[pan].astype(np.float64), cancers,
    )
    plot_ids = torch.as_tensor(displayed, device=device)
    ref_ids = torch.as_tensor(matched, device=device)
    group_ids = torch.as_tensor(np.array(pathway_genes), device=device)
    eligible_ids = torch.as_tensor(eligible, device=device)
    rows = torch.arange(len(displayed), device=device)
    plot_in_eligible = torch.as_tensor(np.searchsorted(eligible, displayed), device=device)
    groups_in_eligible = plot_in_eligible[:group_ids.numel()].reshape(group_ids.shape)
    controls_in_eligible = torch.as_tensor(np.searchsorted(eligible, matched), device=device)
    group_rows = rows[:group_ids.numel()].reshape(group_ids.shape)
    off_diag = ~torch.eye(GENES_PER_GROUP, dtype=torch.bool, device=device)
    similarities, within, controls, anchor_scores, hashes = [], [], [], [], []
    overlaps, local_within, local_controls = [], [], []
    print(f"Encoding {len(selected)} tumors from {len(groups)} cancers on {device}", flush=True)
    for step in (0, best_step):
        if step == 0:
            adapter, record = load_initial("M1000_128d", 0, device=device)
        else:
            adapter, record = load_best(step, device=device)
        matrix = np.zeros((len(displayed), len(displayed)))
        overlap = np.zeros_like(matrix)
        anchor_mean = np.zeros(len(eligible))
        pathway_values, control_values = [], []
        pathway_hits, control_hits = [], []
        with torch.inference_mode():
            for i, row in enumerate(pan[selected], 1):
                x = torch.from_numpy(np.array(profiles[row:row + 1], copy=True)).to(device)
                tokens = adapter.backbone.encode_tokens(x)[0]
                normalized = torch.nn.functional.normalize(tokens, dim=1)
                points = normalized[plot_ids]
                candidates = normalized[eligible_ids]
                matrix += (points @ points.T).cpu().numpy()
                anchor_mean += (candidates @ normalized[anchor]).cpu().numpy()
                groups_in_space = normalized[group_ids]
                pathway_values.append((groups_in_space @ groups_in_space.transpose(-1, -2))
                                      [:, off_diag].mean(dim=1).cpu().numpy())
                reference = normalized[ref_ids]
                control_values.append((groups_in_space[:, :, None, :] * reference)
                                      .sum(dim=-1).mean(dim=(1, 2)).cpu().numpy())
                nearby = points @ candidates.T
                nearby[rows, plot_in_eligible] = -torch.inf
                top20 = nearby.topk(20, dim=1).indices
                membership = torch.zeros_like(nearby).scatter_(1, top20, 1)
                overlap += (membership @ membership.T / 20).cpu().numpy()
                same = membership[group_rows[:, :, None], groups_in_eligible[:, None, :]]
                background = membership[group_rows[:, :, None], controls_in_eligible]
                pathway_hits.append(same[:, off_diag].mean(dim=1).cpu().numpy())
                control_hits.append(background.mean(dim=(1, 2)).cpu().numpy())
                if i % 24 == 0 or i == len(selected):
                    print(f"step {step}: {i}/{len(selected)} tumors", flush=True)
        hashes.append(record["checkpoint_sha256"])
        similarities.append(matrix / len(selected))
        within.append(pathway_values)
        controls.append(control_values)
        anchor_scores.append(anchor_mean / len(selected))
        overlaps.append(overlap / len(selected))
        local_within.append(pathway_hits)
        local_controls.append(control_hits)
        del adapter

    npz(
        OUTPUT, steps=np.array([0, best_step]), checkpoint_hashes=np.array(hashes),
        patient_rows=pan[selected], cancers=cancers[selected], pathways=np.array(SELECTED),
        displayed_genes=genes[displayed], similarities=np.array(similarities),
        within=np.array(within), controls=np.array(controls), coexpression_error=mismatch,
        neighbor_overlap=np.array(overlaps), local_within=np.array(local_within),
        local_controls=np.array(local_controls),
        anchor_genes=genes[eligible], anchor_members=anchor_group[eligible],
        anchor_similarity=np.array(anchor_scores),
    )
    print(OUTPUT, flush=True)


def choose_genes_with_wnt(reactome, accessions, genes, original_genes):
    indices = {name: index for index, name in enumerate(genes)}
    original = np.array([indices[name] for name in original_genes]).reshape(-1, GENES_PER_GROUP)
    previous_groups = (*original[:-1], np.empty(0, dtype=int), original[-1])
    membership = reactome[[accessions.index(accession) for accession in SELECTED_WITH_WNT]]
    memberships_per_gene = membership.sum(axis=0)
    exclusive = membership & (memberships_per_gene == 1)
    background = reactome.any(axis=0) & (memberships_per_gene == 0)
    rng = np.random.default_rng(SEED)
    groups = []
    for mask, previous in zip((*exclusive, background), previous_groups, strict=True):
        retained = previous[mask[previous]]
        candidates = np.setdiff1d(np.flatnonzero(mask), retained, assume_unique=True)
        new_genes = rng.choice(candidates, GENES_PER_GROUP - len(retained), replace=False)
        groups.append(np.sort(np.concatenate((retained, new_genes))))
    return np.concatenate(groups)


def extract_with_wnt(device):
    import torch
    from fdx_m1000_72k_study.common import npz
    from .paper_biology import annotations, load_checkpoint, steps

    with np.load(OUTPUT) as source:
        np.testing.assert_array_equal(source["pathways"], SELECTED)
        np.testing.assert_array_equal(source["steps"], steps())
        rows = source["patient_rows"]
        cancers = source["cancers"]
        hashes = source["checkpoint_hashes"]
        original_genes = source["displayed_genes"]
    membership, accessions = annotations()
    genes = np.array((PREPARED / "gene_names.txt").read_text().splitlines())
    displayed = choose_genes_with_wnt(membership, accessions, genes, original_genes)
    profiles = np.load(PREPARED / "model_input.npy", mmap_mode="r")
    print(f"Encoding {len(rows)} tumors and {len(displayed)} displayed genes per checkpoint on {device}", flush=True)

    similarities = []
    for step, expected_hash in zip(steps(), hashes, strict=True):
        adapter, record = load_checkpoint(step, device=device)
        if record["checkpoint_sha256"] != expected_hash:
            raise ValueError(f"Checkpoint identity differs at step {step}")
        ids = torch.as_tensor(displayed, device=adapter.device)
        total = torch.zeros((len(ids), len(ids)), dtype=torch.float64, device=adapter.device)
        batch_size = 4 if adapter.device.type == "cpu" else 8
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                x = torch.as_tensor(profiles[batch], device=adapter.device)
                tokens = adapter.backbone.encode_tokens(x).index_select(1, ids)
                unit = torch.nn.functional.normalize(tokens, dim=-1)
                total += (unit @ unit.transpose(-1, -2)).sum(dim=0, dtype=torch.float64)
                done = start + len(batch)
                if done % 24 == 0 or done == len(rows):
                    print(f"Step {step}: {done}/{len(rows)} tumors", flush=True)
        matrix = (total / len(rows)).cpu().numpy()
        if not np.isfinite(matrix).all() or not np.allclose(np.diag(matrix), 1):
            raise ValueError(f"Invalid gene similarities at step {step}")
        similarities.append(matrix)
        del adapter
    npz(WNT_OUTPUT, steps=np.array(steps()), checkpoint_hashes=hashes, patient_rows=rows, cancers=cancers,
        pathways=np.array(SELECTED_WITH_WNT), displayed_genes=genes[displayed], similarities=np.stack(similarities))
    print(WNT_OUTPUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--with-wnt", action="store_true", help="Extract the four-pathway t-SNE panel with WNT signaling.")
    args = parser.parse_args()
    if args.with_wnt:
        extract_with_wnt(args.device)
    else:
        extract(args.device)
