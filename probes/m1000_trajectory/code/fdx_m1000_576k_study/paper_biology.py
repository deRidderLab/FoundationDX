"""Frozen inference and shared inputs for the four paper biology probes."""

import argparse
import json
from pathlib import Path

import numpy as np


STUDY = Path(__file__).resolve().parent
REPO = STUDY.parent
AXIS = REPO / "fdx_axis_study"
P3 = AXIS / "extended_probes/pan_cancer_probe3"
PAN = AXIS / "prepared"
EARLY = REPO / "fdx_m1000_72k_study"
MUTATION = EARLY / "prepared/mutation"
OUT = STUDY / "exports/paper_biology"
MODEL = "M1000_128d"
PROGRAMS = {
    "R-HSA-913531": "Interferon signaling",
    "R-HSA-73894": "DNA repair",
    "R-HSA-1474244": "Extracellular matrix organization",
}
SEED = 20261127


def read_json(path):
    return json.loads(path.read_text())


def best_step():
    return read_json(STUDY / "exports/results.json")["training"]["best_step"]


def epoch(step):
    return step / read_json(STUDY / "plan.json")["settings"]["steps_per_epoch"]


def steps():
    return (0, best_step())


def write_npz(name, **data):
    from fdx_m1000_72k_study.common import npz

    npz(OUT / name, **data)


def load_checkpoint(step, device="cuda"):
    from fdx_m1000_72k_study.common import full_precision, load_model as load_initial

    full_precision()
    if step == 0:
        return load_initial(MODEL, 0, device=device)
    from .common import load_model

    return load_model(step, device=device)


def annotations():
    with np.load(PAN / "pathways.npz") as data:
        keep = data["collections"] == "Reactome"
        membership = data["membership"][keep].astype(bool)
        accessions = [name.rsplit(":", 1)[1] for name in data["names"][keep]]
    return membership, accessions


def pan_cohort():
    patients = read_json(PAN / "patients.json")
    rows = np.load(PAN / "pan_cancer_indices.npy")
    cohort = [patients[i] for i in rows]
    profiles = np.load(PAN / "model_input.npy", mmap_mode="r")
    return rows, cohort, profiles


def balanced_subset(cancers, count, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([
        np.sort(rng.choice(np.flatnonzero(cancers == cancer), count, replace=False))
        for cancer in np.unique(cancers)
    ])


def shuffle_within_cancer(values, cancers, seed):
    rng = np.random.default_rng(seed)
    result = np.empty_like(values)
    columns = np.arange(values.shape[1])
    for cancer in np.unique(cancers):
        rows = np.flatnonzero(cancers == cancer)
        permutation = np.argsort(rng.random((len(rows), len(columns))), axis=0)
        result[rows] = values[rows[permutation], columns]
        np.testing.assert_array_equal(np.sort(result[rows], axis=0), np.sort(values[rows], axis=0))
    return result


class PathwayEnrichment:
    """Exact top-20 macro excess hits using pre-aggregated pathway edge weights."""

    def __init__(self, membership, device):
        import torch

        eligible = np.flatnonzero(membership.any(axis=0))
        self.eligible = torch.as_tensor(eligible, device=device)
        pathway_sizes = membership.sum(axis=1)
        annotation = torch.as_tensor(membership[:, eligible], device=device, dtype=torch.float64)
        weights = torch.as_tensor(1 / (len(membership) * pathway_sizes), device=device)
        self.edge_weights = annotation.T @ (annotation * weights[:, None])
        self.chance = np.mean(20 * (pathway_sizes - 1) / (len(eligible) - 1))
        self.indices = torch.arange(len(eligible), device=device)

    def score(self, tokens):
        import torch

        h = tokens[self.eligible].to(torch.float64)
        norms = h.norm(dim=-1, keepdim=True)
        if not bool((torch.isfinite(h).all() & (norms > 1e-12).all()).item()):
            raise ValueError("Nonfinite or zero-norm annotated gene token")
        normalized = h / norms
        total = torch.zeros((), device=h.device, dtype=torch.float64)
        for query in self.indices.split(2048):
            scores = (normalized[query] @ normalized.T).clamp_(-1, 1)
            row = self.indices[:len(query)]
            scores[row, query] = -torch.inf
            values, neighbors = scores.topk(21, dim=1)
            tied = values[:, 19] == values[:, 20]
            if bool(tied.any().item()):
                neighbors[tied, :20] = torch.argsort(
                    scores[tied], descending=True, stable=True, dim=1,
                )[:, :20]
            total += self.edge_weights[query[:, None], neighbors[:, :20]].sum()
        return total.item() - self.chance


def saved_intact_enrichment(step, selected):
    source = EARLY if step == 0 else STUDY
    file = source / "probes" / MODEL / f"step_{step:06d}/p12/pathway.npz"
    with np.load(file) as data:
        reactome = data["collections"] == "Reactome"
        hits, chance, counts = (data[key][np.ix_(selected, reactome)] for key in ("hits", "chance", "counts"))
    return ((hits - chance) / counts).mean(axis=1)


def layer_probe(step):
    import torch

    membership, _ = annotations()
    rows, cohort, profiles = pan_cohort()
    cancers = np.array([p["cancer"] for p in cohort])
    selected = balanced_subset(cancers, 8, SEED)
    real = profiles[rows[selected]]
    shuffled = shuffle_within_cancer(real, cancers[selected], SEED + 1)
    adapter, record = load_checkpoint(step)
    scoring = PathwayEnrichment(membership, adapter.device)
    backbone = adapter.backbone.global_encoder
    tokens = []
    hooks = [
        layer.register_forward_hook(lambda _layer, _args, output: tokens.append(output))
        for layer in (backbone.input_ln, *backbone.isabs)
    ]
    scores = np.empty((2, len(selected), len(hooks)))
    try:
        with torch.inference_mode():
            for condition, matrix in enumerate((real, shuffled)):
                for i, row in enumerate(matrix):
                    tokens.clear()
                    adapter.backbone.encode_tokens(torch.as_tensor(row[None, :], device=adapter.device))
                    if len(tokens) != len(hooks):
                        raise RuntimeError("A layer output was not recorded")
                    scores[condition, i] = [scoring.score(hidden[0]) for hidden in tokens]
                    if (i + 1) % 24 == 0 or i + 1 == len(matrix):
                        print(f"{step=} {condition=} {i + 1}/{len(matrix)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()

    expected = saved_intact_enrichment(step, selected)
    np.testing.assert_allclose(scores[0, :, -1], expected, atol=1e-10, rtol=1e-10)
    write_npz(
        f"layers_{step:06d}.npz", step=step, checkpoint=record["checkpoint_sha256"],
        scores=scores, rows=rows[selected], cancers=cancers[selected],
        conditions=np.array(["intact", "shuffled"]), intact_final_reference=expected,
    )


def pool(adapter, profiles, genes, batch_size=8):
    import torch

    ids = torch.as_tensor(genes, device=adapter.device)
    result = []
    with torch.inference_mode():
        for start in range(0, len(profiles), batch_size):
            batch = np.ascontiguousarray(profiles[start:start + batch_size, genes])
            x = torch.as_tensor(batch, device=adapter.device, dtype=torch.float32)
            h = adapter.backbone.encode_tokens(x, ids)
            z = adapter.pool(h, ids)[:, 0]
            if not bool(torch.isfinite(z).all().item()):
                raise ValueError("Nonfinite pooled feature")
            result.append(z.cpu().numpy())
    return np.concatenate(result)


def masked_inputs():
    membership, accessions = annotations()
    rows, cohort, profiles = pan_cohort()
    expected = [(p["patient"], p["cancer"]) for p in read_json(P3 / "patients.json")]
    if [(p["patient"], p["cancer"]) for p in cohort] != expected:
        raise ValueError("Pathway recovery split differs from the pan-cancer cohort")
    base = np.array(read_json(P3 / "pathways.json")["visible_context"])
    background = np.setdiff1d(np.arange(profiles.shape[1]), base)
    background = np.random.default_rng(SEED + 2).permutation(background)
    visible, withheld = [], []
    for accession in PROGRAMS:
        mask = membership[accessions.index(accession)]
        remaining = base[~mask[base]]
        replacement = background[~mask[background]][:len(base) - len(remaining)]
        genes = np.sort(np.concatenate([remaining, replacement]))
        if len(np.unique(genes)) != len(base) or np.any(mask[genes]):
            raise ValueError("The pathway mask or context size is invalid")
        visible.append(genes)
        withheld.append(np.flatnonzero(mask))
    return rows, cohort, profiles, visible, withheld


def masked_probe(step):
    rows, _, profiles, visible, _ = masked_inputs()
    adapter, record = load_checkpoint(step)
    matrix = profiles[rows]
    features = []
    for accession, genes in zip(PROGRAMS, visible):
        print(f"Encoding {step=} with {PROGRAMS[accession]} withheld", flush=True)
        features.append(pool(adapter, matrix, genes))
    write_npz(
        f"masked_features_{step:06d}.npz", step=step, checkpoint=record["checkpoint_sha256"],
        features=np.array(features), rows=rows, accessions=np.array(list(PROGRAMS)),
        visible=np.stack(visible),
    )


def mutation_probe(step):
    adapter, record = load_checkpoint(step)
    x = np.load(MUTATION / "model_input.npy", mmap_mode="r")
    patients = read_json(MUTATION / "patients.json")
    features = np.empty((len(x), 128), np.float32)
    for cancer in sorted({p["cancer"] for p in patients}):
        rows = np.flatnonzero([p["cancer"] == cancer for p in patients])
        print(f"Encoding {cancer}: {len(rows)} patients at step {step}", flush=True)
        features[rows] = pool(adapter, x[rows], np.arange(x.shape[1]))
    write_npz(
        f"mutation_features_{step:06d}.npz", step=step, checkpoint=record["checkpoint_sha256"],
        features=features, rows=np.arange(len(x)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("layers", "masked", "mutation"))
    parser.add_argument("step", type=int, choices=steps())
    args = parser.parse_args()
    workers = {"layers": layer_probe, "masked": masked_probe, "mutation": mutation_probe}
    workers[args.probe](args.step)
