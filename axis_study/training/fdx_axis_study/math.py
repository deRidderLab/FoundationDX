"""FP64 geometry, exact tied neighbors, pathway arithmetic and patient-weighted pairs."""
import numpy as np


def cosine_from_gram(gram, threshold=1e-12):
    a = np.asarray(gram, np.float64)
    norms = np.sqrt(np.maximum(np.diag(a), 0.))
    if not np.isfinite(a).all() or (norms <= threshold).any():
        raise ValueError('Invalid or zero-norm sample representation')
    result = 1. - np.clip(a / (norms[:, None] * norms[None, :]), -1., 1.)
    result = (result + result.T) / 2
    np.fill_diagonal(result, 0.)
    return result


def token_grams(tokens, mean, chunk=8192):
    import torch
    flat = tokens.reshape(len(tokens), -1)
    center = mean.reshape(-1)
    raw = torch.zeros((len(tokens), len(tokens)), dtype=torch.float64, device=tokens.device)
    centered = torch.zeros_like(raw)
    for begin in range(0, flat.shape[1], chunk):
        part = flat[:, begin:begin+chunk].to(torch.float64)
        raw.addmm_(part, part.T)
        shifted = part - center[begin:begin+chunk]
        centered.addmm_(shifted, shifted.T)
    return raw.cpu().numpy(), centered.cpu().numpy()


def class_pairs(distance, labels, weights=None):
    d = np.asarray(distance, np.float64); y = np.asarray(labels)
    w = np.ones(len(y), np.float64) if weights is None else np.asarray(weights, np.float64)
    if not np.isfinite(d).all() or d.shape != (len(y), len(y)) or (w < 0).any():
        raise ValueError('Invalid distance or patient weights')
    matrix = np.empty((4, 4), np.float64)
    for c in range(4):
        a = np.flatnonzero(y == c)
        for e in range(c, 4):
            b = np.flatnonzero(y == e)
            pair_w = w[a, None] * w[b][None, :]
            if c == e:
                pair_w *= np.triu(np.ones((len(a), len(a)), dtype=bool), 1)
            denom = pair_w.sum()
            matrix[c, e] = matrix[e, c] = np.sum(d[np.ix_(a, b)] * pair_w) / denom if denom > 0 else np.nan
    within = np.diag(matrix).mean(); between = matrix[np.triu_indices(4, 1)].mean()
    return matrix, np.array([within, between, between-within])


def gene_neighbors(tokens, query_ids, k=20, block=256, threshold=1e-12, candidate_mask=None):
    """Yield canonical tie-resolved top-k indices without storing the G x G matrix."""
    import torch
    h = tokens.to(torch.float64)
    norms = torch.linalg.vector_norm(h, dim=1)
    valid = torch.isfinite(h).all(1) & (norms > threshold)
    allowed = torch.ones(len(h), dtype=torch.bool, device=h.device) if candidate_mask is None else torch.as_tensor(candidate_mask, dtype=torch.bool, device=h.device)
    if allowed.shape != valid.shape or not bool(allowed[torch.as_tensor(query_ids, device=h.device)].all()):
        raise ValueError('Queries must belong to the declared candidate universe')
    candidate_ids = torch.nonzero(valid & allowed).flatten()
    if len(candidate_ids) < k+1:
        raise ValueError('Insufficient valid gene candidates')
    normalized = h / norms.clamp_min(threshold)[:, None]
    candidate_tokens = normalized[candidate_ids]
    for begin in range(0, len(query_ids), block):
        ids = torch.as_tensor(query_ids[begin:begin+block], device=h.device)
        ids = ids[valid[ids]]
        if not len(ids):
            continue
        scores = normalized[ids] @ candidate_tokens.T
        scores.clamp_(-1., 1.)
        scores[torch.arange(len(ids), device=h.device), torch.searchsorted(candidate_ids, ids)] = -torch.inf
        values, selected = torch.topk(scores, k+1, dim=1, largest=True, sorted=True)
        boundary_tie = values[:, k-1] == values[:, k]
        # Only tied boundary rows need sorting the entire candidate set.
        for row in torch.nonzero(boundary_tie).flatten().tolist():
            selected[row, :k] = torch.argsort(scores[row], descending=True, stable=True)[:k]
        result = candidate_ids[selected[:, :k]].cpu().numpy()
        top_scores = torch.gather(scores, 1, selected[:, :k]).cpu().numpy()
        for row in range(len(result)):
            result[row] = result[row][np.lexsort((result[row], -top_scores[row]))]
        yield ids.cpu().numpy(), result, int(boundary_tie.sum()), valid.cpu().numpy()


def pathway_counts(tokens, membership, k=20, block=256, threshold=1e-12, audit_queries=16,
                   membership_device=None, verify_cpu_counts=False):
    import torch
    m = np.asarray(membership, dtype=np.uint8)
    annotated = m.any(0)
    query_ids = np.flatnonzero(annotated)
    hits = np.zeros(len(m), np.float64); counts = np.zeros(len(m), np.int64)
    gpu_membership = membership_device
    if tokens.device.type == 'cuda' and gpu_membership is None:
        gpu_membership = torch.as_tensor(m,device=tokens.device)
    gpu_hits = torch.zeros(len(m),dtype=torch.int64,device=tokens.device) if gpu_membership is not None else None
    gpu_counts = torch.zeros_like(gpu_hits) if gpu_hits is not None else None
    ties = 0; audit = []; valid = None
    for ids, neighbors, tied, valid in gene_neighbors(tokens, query_ids, k, block, threshold, annotated):
        if gpu_membership is not None:
            ids_device=torch.as_tensor(ids,device=tokens.device)
            neighbors_device=torch.as_tensor(neighbors,device=tokens.device)
            is_query_gpu=gpu_membership[:,ids_device]
            matches_gpu=gpu_membership[:,neighbors_device].sum(dim=2,dtype=torch.int32)
            increment=(matches_gpu*is_query_gpu).sum(dim=1,dtype=torch.int64)
            count_increment=is_query_gpu.sum(dim=1,dtype=torch.int64)
            gpu_hits += increment; gpu_counts += count_increment
            if verify_cpu_counts:
                matched=m[:,neighbors].sum(axis=2,dtype=np.uint16)
                np.testing.assert_array_equal(increment.cpu().numpy(),(matched*m[:,ids]).sum(axis=1,dtype=np.uint64))
                np.testing.assert_array_equal(count_increment.cpu().numpy(),m[:,ids].sum(axis=1,dtype=np.int64))
        else:
            is_query = m[:, ids]
            match_counts = m[:, neighbors].sum(axis=2, dtype=np.uint16)
            hits += (match_counts * is_query).sum(axis=1, dtype=np.uint64)
            counts += is_query.sum(axis=1, dtype=np.int64)
        ties += tied
        if len(audit) < audit_queries:
            audit.extend([{'query': int(g), 'neighbors': list(map(int, nn))}
                          for g, nn in zip(ids[:audit_queries-len(audit)], neighbors)])
    if valid is None:
        raise ValueError('No valid annotated gene queries')
    if gpu_hits is not None:
        hits=gpu_hits.cpu().numpy().astype(np.float64); counts=gpu_counts.cpu().numpy()
    sizes = m[:, valid].sum(axis=1, dtype=np.int64)
    candidate_count = int((valid & annotated).sum())
    chance = counts * k * np.maximum(sizes-1, 0) / (candidate_count-1)
    return hits, counts, chance, {'boundary_ties': ties, 'valid_genes': int(valid.sum()),
                                 'invalid_genes': int((~valid).sum()), 'candidate_genes': candidate_count,
                                 'annotated_genes': int(annotated.sum()),
                                 'excluded_unannotated_genes': int((~annotated).sum()), 'audit': audit}


def collection_pathway_counts(tokens, membership, collections, k=20, block=256, threshold=1e-12,
                              membership_devices=None, verify_cpu_counts=False):
    """Search each collection's annotated universe, keeping the full encoded context."""
    labels = np.asarray(collections); m = np.asarray(membership, np.uint8)
    if len(labels) != len(m):
        raise ValueError('Pathway collection labels do not match membership rows')
    hits = np.zeros(len(m), np.float64); counts = np.zeros(len(m), np.int64); chance = np.zeros(len(m), np.float64)
    quality = {}
    for name in sorted(set(labels.tolist())):
        ids = np.flatnonzero(labels == name)
        device_m = None if membership_devices is None else membership_devices[name]
        hits[ids], counts[ids], chance[ids], quality[name] = pathway_counts(
            tokens, m[ids], k, block, threshold, membership_device=device_m, verify_cpu_counts=verify_cpu_counts)
    return hits, counts, chance, {'collections': quality}


def pathway_patient_scores(hits, counts):
    values = np.divide(hits, counts, out=np.full_like(hits, np.nan, dtype=np.float64), where=counts > 0)
    return values, np.nanmean(values, axis=1)
