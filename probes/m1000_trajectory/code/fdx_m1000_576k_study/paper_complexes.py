"""Rank experimentally annotated human CORUM partners within Reactome pathways."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations

import numpy as np

from .paper_biology import (
    OUT, PAN, SEED, annotations, balanced_subset, load_checkpoint, pan_cohort, steps, write_npz,
)


SOURCE = "https://mips.helmholtz-muenchen.de/fastapi-corum/public/file/download_current_file?file_id=human&file_format=txt"
CORUM = OUT / "corum_human.tsv"
CORUM_SHA256 = "5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282"
BROAD_MINIMUM = 100
CORRELATION_CALIPER = .02


def documented_partners(genes):
    if sha256(CORUM.read_bytes()).hexdigest() != CORUM_SHA256:
        raise ValueError("Unexpected CORUM source")
    lookup = {gene.upper(): i for i, gene in enumerate(genes)}
    if len(lookup) != len(genes):
        raise ValueError("Ambiguous canonical gene symbols")
    partners = defaultdict(set)
    complexes = 0
    with CORUM.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle, delimiter="\t"):
            if record["organism"] != "Human" or not record["pmid"].strip():
                continue
            subunits = {gene.strip().upper() for gene in record["subunits_gene_name"].split(";")}
            ids = sorted(lookup[name] for name in subunits if name in lookup)
            if len(ids) < 2:
                continue
            complexes += 1
            for a, b in combinations(ids, 2):
                partners[a].add(b)
                partners[b].add(a)
    return partners, complexes


def matched_pairs(broad, expression, cancers, partners):
    """Match within an exact shared broad pathway, holding the anchor gene fixed."""
    for cancer in np.unique(cancers):
        rows = cancers == cancer
        expression[rows] -= expression[rows].mean(axis=0)
    norms = np.linalg.norm(expression, axis=0)
    panel = np.array(sorted(g for g in partners if broad[:, g].any() and norms[g] > 0))
    standardized = expression[:, panel] / norms[panel]
    correlation = standardized.T @ standardized
    pathway_membership = broad[:, panel]
    panel_indices = {gene: i for i, gene in enumerate(panel)}
    records, similarities = [], []
    eligible_positives = 0
    for i, anchor in enumerate(panel):
        annotated = sorted(panel_indices[p] for p in partners[anchor] if p in panel_indices)
        active = pathway_membership[pathway_membership[:, i]]
        path_controls = active.copy()
        path_controls[:, [i, *annotated]] = False
        candidate_cache = {}
        for partner in annotated:
            shared = tuple(np.flatnonzero(active[:, partner]))
            if not shared:
                continue
            eligible_positives += 1
            if shared not in candidate_cache:
                candidate_cache[shared] = np.flatnonzero(path_controls[list(shared)].any(axis=0))
            candidates = candidate_cache[shared]
            if not len(candidates):
                continue
            differences = np.abs(correlation[i, candidates] - correlation[i, partner])
            nearest = differences.argmin()
            if differences[nearest] <= CORRELATION_CALIPER:
                control = candidates[nearest]
                records.append((anchor, panel[partner], panel[control]))
                similarities.append((correlation[i, partner], correlation[i, control]))
    return np.asarray(records), np.asarray(similarities), eligible_positives


def prepare():
    genes = np.array((PAN / "gene_names.txt").read_text().splitlines())
    membership, _ = annotations()
    broad = membership[membership.sum(axis=1) >= BROAD_MINIMUM]
    partners, complex_count = documented_partners(genes)
    rows, cohort, profiles = pan_cohort()
    cancers = np.array([patient["cancer"] for patient in cohort])
    pairs, correlations, eligible = matched_pairs(broad, profiles[rows].astype(float), cancers, partners)
    if len(pairs) < 100 or correlations.shape != (len(pairs), 2):
        raise ValueError("Insufficient coexpression-matched CORUM pairs")
    if np.max(np.abs(correlations[:, 0] - correlations[:, 1])) > CORRELATION_CALIPER:
        raise ValueError("Unmatched pair escaped the coexpression caliper")
    selected = balanced_subset(cancers, 8, SEED)
    write_npz(
        "complex_pairs.npz", pairs=pairs, correlations=correlations, eligible_positives=eligible,
        genes=genes, complex_count=complex_count, corum_sha256=CORUM_SHA256, corum_url=SOURCE,
        broad_minimum=BROAD_MINIMUM, caliper=CORRELATION_CALIPER,
        tumor_rows=rows[selected], cancers=cancers[selected],
    )
    print(f"Matched {len(pairs):,}/{eligible:,} ordered pairs over "
          f"{len(np.unique(pairs[:, 0])):,} anchor genes", flush=True)


def rank_pairs(averages, pairs, anchors, gallery, broad):
    anchor_index = {gene: i for i, gene in enumerate(anchors)}
    eligible = np.flatnonzero(broad.any(axis=0))
    if not np.array_equal(eligible, gallery):
        raise ValueError("Protein-complex ranking gallery differs from the pathway universe")
    positions = np.empty(len(gallery), dtype=int)
    results = np.empty((len(pairs), 2), dtype=int)
    gallery_counts = np.empty(len(anchors), dtype=int)
    first = np.searchsorted(pairs[:, 0], anchors)
    for index, (anchor, start, stop) in enumerate(zip(anchors, first, [*first[1:], len(pairs)])):
        if anchor_index[anchor] != index or not np.all(pairs[start:stop, 0] == anchor):
            raise ValueError("The matched pairs must be sorted by anchor")
        within = broad[broad[:, anchor]].any(axis=0)[gallery]
        eligible = np.flatnonzero(within & (gallery != anchor))
        scores = averages[index, eligible]
        order = eligible[np.argsort(-scores, kind="stable")]
        gallery_counts[index] = len(order)
        positions.fill(-1)
        positions[order] = np.arange(1, len(order) + 1)
        results[start:stop] = positions[np.searchsorted(gallery, pairs[start:stop, 1:])]
    if (results < 1).any():
        raise ValueError("A matched pair fell outside its ranking gallery")
    return results, gallery_counts


def probe(step):
    import torch

    with np.load(OUT / "complex_pairs.npz") as data:
        pairs, tumor_rows, cancers = (data[key] for key in ("pairs", "tumor_rows", "cancers"))
    membership, _ = annotations()
    broad = membership[membership.sum(axis=1) >= BROAD_MINIMUM]
    gallery = np.flatnonzero(broad.any(axis=0))
    anchors = np.unique(pairs[:, 0])
    rows, _, profiles = pan_cohort()
    if not np.isin(tumor_rows, rows).all():
        raise ValueError("The matched-protein tumor subset differs from pan-cancer inputs")
    adapter, record = load_checkpoint(step)
    device = adapter.device
    candidates = torch.as_tensor(gallery, device=device)
    anchor_ids = torch.as_tensor(np.searchsorted(gallery, anchors), device=device)
    sums = torch.zeros((len(anchors), len(gallery)), device=device, dtype=torch.float64)
    with torch.inference_mode():
        for i, row in enumerate(tumor_rows, 1):
            profile = torch.as_tensor(np.array(profiles[row:row + 1], copy=True), device=device)
            h = adapter.backbone.encode_tokens(profile)[0, candidates].to(torch.float64)
            norms = h.norm(dim=-1, keepdim=True)
            if not bool((torch.isfinite(h).all() & (norms > 1e-12).all()).item()):
                raise ValueError("Invalid protein-complex gene token")
            h = h / norms
            sums.addmm_(h[anchor_ids], h.T)
            if i % 48 == 0 or i == len(tumor_rows):
                print(f"Complex ranks, {step=}: {i}/{len(tumor_rows)} tumors", flush=True)
    results, gallery_counts = rank_pairs(sums.cpu().numpy() / len(tumor_rows), pairs, anchors, gallery, broad)
    write_npz(
        f"complex_ranks_{step:06d}.npz", step=step, ranks=results, anchors=anchors,
        gallery_counts=gallery_counts, tumor_rows=tumor_rows, cancers=cancers,
        checkpoint=record["checkpoint_sha256"], corum_sha256=CORUM_SHA256,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "rank"))
    parser.add_argument("step", type=int, nargs="?", choices=steps())
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.step is None:
        parser.error("rank requires a checkpoint step")
    else:
        probe(args.step)
