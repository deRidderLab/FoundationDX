"""Preserved BulkRNABERT upper-boundary policy; no silent general clipping."""
import numpy as np


def saturate_expression_token_ids(tokens, n_bins=64):
    values = np.asarray(tokens)
    if not np.issubdtype(values.dtype, np.integer) or n_bins != 64:
        raise ValueError('Expected integer expression IDs and the 64-bin checkpoint')
    if values.min(initial=0) < 0 or values.max(initial=0) > n_bins:
        raise ValueError('Expression tokenizer produced IDs outside 0..64')
    result = values.copy()
    boundary = result == n_bins
    result[boundary] = n_bins - 1
    return result, {'policy': 'only_upper_boundary_64_to_63', 'n_saturated': int(boundary.sum())}
