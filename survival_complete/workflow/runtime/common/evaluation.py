"""Small outcome/metric audits; no fitted model or direction selection."""
import numpy as np


def concordance(time, event, risk):
    t, e, r = np.asarray(time, float), np.asarray(event, int), np.asarray(risk, float)
    if not (len(t) == len(e) == len(r)) or not np.isfinite(t).all() or not np.isfinite(r).all():
        raise ValueError('Invalid survival arrays')
    if not np.isin(e, [0, 1]).all():
        raise ValueError('Invalid event coding')
    comparable = (e[:, None] == 1) & ((t[:, None] < t[None, :]) |
        ((t[:, None] == t[None, :]) & (e[None, :] == 0)))
    pairs = int(comparable.sum())
    if not pairs:
        return float('nan')
    higher, tied = r[:, None] > r[None, :], r[:, None] == r[None, :]
    return float(((comparable & higher).sum() + .5 * (comparable & tied).sum()) / pairs)


def standardize_fold_risk(risk, folds):
    risk, folds = np.asarray(risk, float), np.asarray(folds)
    if not np.isfinite(risk).all():
        raise ValueError('Nonfinite held-out score')
    output = np.empty_like(risk)
    audit = []
    for fold in sorted(set(folds)):
        ix = folds == fold
        sd = risk[ix].std(ddof=1) if ix.sum() > 1 else 0.
        constant = not np.isfinite(sd) or sd == 0
        output[ix] = 0 if constant else (risk[ix] - risk[ix].mean()) / sd
        audit.append({'fold': int(fold), 'constant': bool(constant), 'sample_sd': float(sd)})
    return output, audit
