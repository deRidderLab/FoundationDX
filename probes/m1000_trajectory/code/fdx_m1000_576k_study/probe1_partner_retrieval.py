"""Probe 1 retrieval curves for pathway partners and coexpression-matched genes."""

import argparse

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .paper_biology import (
    EARLY, MODEL, OUT, PAN, SEED, STUDY, balanced_subset, load_checkpoint, pan_cohort, steps, write_npz,
)
from .paper_complexes import CORRELATION_CALIPER


LIBRARIES = ("Reactome", "KEGG")
CUTOFFS = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
PATIENTS_PER_CANCER = 8


def library_inputs(library):
    with np.load(PAN / "pathways.npz") as data:
        selected = data["collections"] == library
        membership = data["membership"][selected].astype(bool)
        names = data["names"][selected]
    genes = np.flatnonzero(membership.any(axis=0))
    return membership[:, genes], genes, names


def closest_matches(row, partners, candidates):
    """Choose the closest correlation from candidates sorted by correlation."""
    ordered = row[candidates]
    position = np.searchsorted(ordered, row[partners])
    left = candidates[np.maximum(position - 1, 0)]
    right = candidates[np.minimum(position, len(candidates) - 1)]
    left_error = np.abs(row[left] - row[partners])
    right_error = np.abs(row[right] - row[partners])
    select_left = (left_error < right_error) | ((left_error == right_error) & (left < right))
    return np.where(select_left, left, right), np.minimum(left_error, right_error)


def match_library(library, expression):
    membership, genes, names = library_inputs(library)
    x = expression[:, genes]
    norms = np.linalg.norm(x, axis=0)
    valid = norms > 0
    candidates = np.flatnonzero(valid)
    unit = x / np.where(valid, norms, 1)
    correlation = unit.T @ unit
    pathway_genes = [np.flatnonzero(p & valid) for p in membership]
    eligible_pairs = np.array([len(g) * (len(g) - 1) for g in pathway_genes])
    triples = np.empty((eligible_pairs.sum(), 4), dtype=np.int32)
    count = 0
    for anchor in candidates:
        row = correlation[anchor]
        ordered = candidates[np.argsort(row[candidates], kind="stable")]
        for path in np.flatnonzero(membership[:, anchor]):
            positive = pathway_genes[path]
            positive = positive[positive != anchor]
            options = ordered[~membership[path, ordered]]
            if len(positive) == 0 or len(options) == 0:
                continue
            comparison, error = closest_matches(row, positive, options)
            keep = error <= CORRELATION_CALIPER
            end = count + keep.sum()
            triples[count:end, 0] = path
            triples[count:end, 1] = anchor
            triples[count:end, 2] = positive[keep]
            triples[count:end, 3] = comparison[keep]
            count = end

    path, anchor, partner, comparison = triples[:count].T
    error = np.abs(correlation[anchor, partner] - correlation[anchor, comparison])
    if (error > CORRELATION_CALIPER).any() or not membership[path, partner].all() or membership[path, comparison].any():
        raise ValueError(f"{library}: a pair failed the matching rule")
    anchor_counts = np.bincount(path * len(genes) + anchor, minlength=len(names) * len(genes))
    anchor_counts = anchor_counts.reshape(len(names), len(genes))
    anchors_by_path = (anchor_counts > 0).sum(axis=1)
    if (anchors_by_path == 0).any():
        raise ValueError(f"{library}: an entire pathway lacks matched pairs")

    # Averaging path means, then anchor means, preserves Probe 1's weighting.
    mass = 1 / (len(names) * anchors_by_path[path] * anchor_counts[path, anchor])
    packed = {}
    for key, target in (("partner", partner), ("comparison", comparison)):
        matrix = coo_matrix((mass, (anchor, target)), shape=(len(genes), len(genes))).tocsr()
        np.testing.assert_allclose(matrix.sum(), 1, atol=1e-12, rtol=1e-12)
        packed.update({f"{key}_{attr}": getattr(matrix, attr) for attr in ("data", "indices", "indptr")})
    write_npz(
        f"probe1_matches_{library.lower()}.npz", **packed, genes=genes, names=names,
        eligible_pairs=eligible_pairs, matched_pairs=anchor_counts.sum(axis=1),
        matched_anchors=anchors_by_path, available_anchors=np.array([len(g) for g in pathway_genes]),
        median_error=np.median(error), max_error=error.max(), caliper=CORRELATION_CALIPER,
    )
    print(f"{library}: {count:,}/{eligible_pairs.sum():,} matched pairs across {len(names)} pathways", flush=True)


def prepare():
    rows, cohort, profiles = pan_cohort()
    cancers = np.array([patient["cancer"] for patient in cohort])
    expression = profiles[rows].astype(np.float64)
    for cancer in np.unique(cancers):
        group = cancers == cancer
        expression[group] -= expression[group].mean(axis=0)
    for library in LIBRARIES:
        match_library(library, expression)


class Retrieval:
    def __init__(self, library, device):
        import torch

        membership, genes, names = library_inputs(library)
        self.genes = torch.as_tensor(genes, device=device)
        self.indices = torch.arange(len(genes), device=device)
        self.cutoffs = torch.as_tensor(CUTOFFS, device=device)
        self.mass = torch.empty((2, len(genes), len(genes)), dtype=torch.float64, device=device)
        with np.load(OUT / f"probe1_matches_{library.lower()}.npz") as data:
            np.testing.assert_array_equal(data["genes"], genes)
            np.testing.assert_array_equal(data["names"], names)
            for i, key in enumerate(("partner", "comparison")):
                arrays = tuple(data[f"{key}_{part}"] for part in ("data", "indices", "indptr"))
                matrix = csr_matrix(arrays, shape=(len(genes), len(genes))).toarray()
                self.mass[i].copy_(torch.from_numpy(matrix))
        annotation = torch.as_tensor(membership, dtype=torch.float64, device=device)
        sizes = membership.sum(axis=1)
        scale = torch.as_tensor(1 / (len(names) * sizes), device=device)
        self.unmatched_mass = annotation.T @ (annotation * scale[:, None])
        self.chance = np.mean(20 * (sizes - 1) / (len(genes) - 1))

    def evaluate(self, tokens):
        import torch

        selected = tokens[self.genes].to(torch.float64)
        norms = selected.norm(dim=1, keepdim=True)
        if not bool((torch.isfinite(selected).all() & (norms > 1e-12).all()).item()):
            raise ValueError("Nonfinite or zero-norm gene token")
        x = selected / norms
        mass_by_rank = torch.zeros((2, int(CUTOFFS[-1])), dtype=torch.float64, device=x.device)
        audit = torch.zeros((), dtype=torch.float64, device=x.device)
        for query in self.indices.split(2048):
            similarity = (x[query] @ x.T).clamp_(-1, 1)
            similarity[self.indices[:len(query)], query] = -torch.inf
            values, order = similarity.topk(int(CUTOFFS[-1]) + 1, dim=1)
            tied = (values[:, self.cutoffs - 1] == values[:, self.cutoffs]).any(dim=1)
            if bool(tied.any().item()):
                order[tied] = torch.argsort(similarity[tied], dim=1, descending=True, stable=True)[:, :order.shape[1]]
            neighbors = order[:, :-1]
            audit += self.unmatched_mass[query[:, None], neighbors[:, :20]].sum()
            mass_by_rank += self.mass[:, query[:, None], neighbors].sum(dim=1)
        recall = mass_by_rank.cumsum(dim=1)[:, self.cutoffs - 1].cpu().numpy()
        return recall, audit.item() - self.chance


def original_top20(step, selected):
    stage = EARLY if step == 0 else STUDY
    path = stage / "probes" / MODEL / f"step_{step:06d}/p12/pathway.npz"
    with np.load(path) as data:
        scores = (data["hits"][selected] - data["chance"][selected]) / data["counts"][selected]
        return np.stack([scores[:, data["collections"] == library].mean(axis=1) for library in LIBRARIES])


def probe(step):
    import torch

    rows, cohort, profiles = pan_cohort()
    cancers = np.array([patient["cancer"] for patient in cohort])
    selected = balanced_subset(cancers, PATIENTS_PER_CANCER, SEED)
    adapter, record = load_checkpoint(step)
    methods = [Retrieval(library, adapter.device) for library in LIBRARIES]
    recalls = np.empty((len(methods), len(selected), 2, len(CUTOFFS)))
    audit = np.empty((len(methods), len(selected)))
    with torch.inference_mode():
        for i, row in enumerate(rows[selected]):
            profile = torch.as_tensor(np.array(profiles[row:row + 1], copy=True), device=adapter.device)
            tokens = adapter.backbone.encode_tokens(profile)[0]
            for lib, retrieval in enumerate(methods):
                recalls[lib, i], audit[lib, i] = retrieval.evaluate(tokens)
            if (i + 1) % 16 == 0 or i + 1 == len(selected):
                print(f"Probe 1 retrieval {step=}: {i + 1}/{len(selected)} tumors", flush=True)
    expected = original_top20(step, selected)
    np.testing.assert_allclose(audit, expected, rtol=1e-10, atol=1e-10)
    write_npz(
        f"probe1_recall_{step:06d}.npz", step=step, checkpoint=record["checkpoint_sha256"],
        recalls=recalls, audit=audit, libraries=np.array(LIBRARIES), cutoffs=CUTOFFS,
        tumor_rows=rows[selected], cancers=cancers[selected],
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
