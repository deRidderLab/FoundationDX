"""Patient bootstrap and collection-specific arithmetic, independent of I/O."""
import numpy as np

P1_METRICS = ['mean_hits', 'precision_at_20', 'chance_hits', 'excess_hits', 'fold_chance',
              'pathways_above_chance', 'fraction_pathways_above_chance', 'pathways_scored']
PAIR_LABELS = [(c, c) for c in range(4)] + [(c, d) for c in range(4) for d in range(c+1,4)]
P2_METRICS = ['within', 'between', 'gap'] + [f'CMS{c+1}_CMS{d+1}' for c,d in PAIR_LABELS]


def stratified_weights(strata, seed, replicates):
    labels = np.asarray(strata); weights = np.zeros((replicates, len(labels)), np.uint16)
    rng = np.random.default_rng(seed)
    for label in sorted(set(labels.tolist())):
        ids = np.flatnonzero(labels == label); n = len(ids)
        if n == 0 or n > np.iinfo(np.uint16).max:
            raise ValueError('Invalid bootstrap stratum size')
        draws = rng.integers(0, n, size=(replicates, n))
        for row, draw in enumerate(draws):
            weights[row, ids] = np.bincount(draw, minlength=n)
    return weights


def pathway_means(hits, counts, chance, collections):
    """Never union pathway memberships or average collections together."""
    hits = np.asarray(hits, np.float64); chance = np.asarray(chance, np.float64)
    counts = np.asarray(counts); collection = np.asarray(collections)
    if hits.shape != counts.shape or chance.shape != hits.shape or len(collection) != hits.shape[1]:
        raise ValueError('Mismatched pathway totals')
    if (counts < 0).any() or (hits < 0).any() or not np.isfinite(hits).all() or not np.isfinite(chance).all():
        raise ValueError('Invalid pathway totals')
    observed = np.divide(hits, counts, out=np.full_like(hits, np.nan), where=counts > 0)
    expected = np.divide(chance, counts, out=np.full_like(chance, np.nan), where=counts > 0)
    names = sorted(set(collection.tolist()))
    basic = np.stack([np.stack([np.nanmean(observed[:,collection == name], axis=1),
                                np.nanmean(expected[:,collection == name], axis=1)],axis=1) for name in names],axis=1)
    if not np.isfinite(basic).all():
        raise ValueError('A patient has no scored pathway in an annotation collection')
    return names, basic, observed, expected


def hit_metrics(basic, k=20):
    a = np.asarray(basic, np.float64); observed, chance = a[...,0], a[...,1]
    fold = np.divide(observed, chance, out=np.full_like(observed,np.nan), where=chance > 0)
    means = np.stack([observed, observed/k, chance, observed-chance, fold],axis=-1)
    return np.concatenate([means, a[...,2:]],axis=-1) if a.shape[-1] > 2 else means


def pathway_support(observed, expected, collections):
    """Patient-level strict above-expectation counts, fractions, and denominators.

    These descriptive indicators are calculated before averaging patients; they
    are not p-values, significance calls, or evidence of pathway activation.
    """
    a = np.asarray(observed, np.float64); b = np.asarray(expected, np.float64)
    labels = np.asarray(collections)
    if a.shape != b.shape or a.ndim != 2 or len(labels) != a.shape[1]:
        raise ValueError('Mismatched per-patient pathway scores')
    output = []
    for name in sorted(set(labels.tolist())):
        ids = labels == name
        valid = np.isfinite(a[:,ids]) & np.isfinite(b[:,ids])
        scored = valid.sum(1)
        if (scored == 0).any():
            raise ValueError('A patient has no scored pathway in an annotation collection')
        above = ((a[:,ids] > b[:,ids]) & valid).sum(1)
        output.append(np.column_stack([above, above/scored, scored]))
    return np.stack(output, axis=1)


def mean_bootstrap(values, weights, selected=None):
    x = np.asarray(values,np.float64); w = np.asarray(weights,np.float64)
    if selected is not None:
        x = x[selected]; w = w[:,selected]
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Invalid bootstrap patient means')
    denominator = w.sum(1)
    if (denominator == 0).any():
        raise ValueError('Bootstrap group has no patients')
    return x.mean(0), (w @ x.reshape(len(x),-1) / denominator[:,None]).reshape((len(w),)+x.shape[1:])


def distance_bootstrap(distance, labels, weights):
    d = np.asarray(distance,np.float64); y = np.asarray(labels); w = np.asarray(weights,np.float64)
    if d.shape != (len(y),len(y)) or w.shape[1] != len(y) or not np.isfinite(d).all():
        raise ValueError('Mismatched patient distances and bootstrap weights')
    if not np.allclose(d,d.T,rtol=0,atol=1e-12) or not np.allclose(np.diag(d),0,atol=1e-12):
        raise ValueError('Distances must be symmetric with zero diagonal')
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError('Invalid patient bootstrap weights')
    output = []
    for c,e in PAIR_LABELS:
        a = np.flatnonzero(y==c); b = np.flatnonzero(y==e)
        wa, wb = w[:,a], w[:,b]
        numerator = np.sum((wa @ d[np.ix_(a,b)]) * wb, axis=1)
        denominator = wa.sum(1)*wb.sum(1)
        if c == e:
            # Repeated draws of the same original patient never create a new pair.
            denominator -= np.square(wa).sum(1)
        output.append(np.divide(numerator,denominator,out=np.full(len(w),np.nan),where=denominator>0))
    pairs = np.stack(output,axis=1)
    within = pairs[:,:4].mean(1); between = pairs[:,4:].mean(1)
    return np.column_stack([within,between,between-within,pairs])


def interval(draws):
    finite = np.asarray(draws,np.float64); finite = finite[np.isfinite(finite)]
    if not len(finite):
        return None,None
    lower,upper = np.quantile(finite,[.025,.975])
    return float(lower),float(upper)
