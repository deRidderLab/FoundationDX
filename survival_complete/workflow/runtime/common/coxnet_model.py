"""Fit and independently check the prespecified Coxnet operating point."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv


def breslow_score(values, time, event, coefficients):
    """Gradient of the sample-normalized, pooled Breslow log likelihood."""
    order = np.argsort(-time, kind='stable')
    times = time[order]
    events = event[order]
    eta = (values @ coefficients)[order]
    starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    deaths = np.add.reduceat(events, starts)
    denominators = np.logaddexp.accumulate(eta)[ends - 1]
    log_hazard = np.full(len(deaths), -np.inf)
    observed = deaths > 0
    log_hazard[observed] = np.log(deaths[observed]) - denominators[observed]
    cumulative = np.logaddexp.accumulate(log_hazard[::-1])[::-1]
    residual = np.empty(len(order), dtype=np.float64)
    residual[order] = (events - np.exp(eta + np.repeat(cumulative, ends - starts))) / len(order)
    return values.T @ residual


def fit(values, time, event, recipe):
    """The null anchor defines the scale. The second point is always used."""
    values = np.asarray(values, dtype=np.float64, order='F')
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=bool)
    outcomes = Surv.from_arrays(event, time)
    ratio, fraction = recipe['l1_ratio'], recipe['alpha_fraction']
    null_score = breslow_score(values, time, event, np.zeros(values.shape[1]))
    null_threshold = float(np.max(np.abs(null_score)))
    if not np.isfinite(null_threshold) or null_threshold <= 0:
        raise ValueError('The training Cox score has no positive alpha_max')
    attempts = []
    controls = ((recipe['tol'], recipe['max_iter']),
                (recipe['retry_tol'], recipe['retry_max_iter']))
    expected_alphas = (null_threshold / ratio) * np.array([1., fraction])
    for tol, max_iter in controls:
        model = CoxnetSurvivalAnalysis(l1_ratio=ratio, n_alphas=2, alpha_min_ratio=fraction,
                                       normalize=False, fit_baseline_model=False,
                                       tol=tol, max_iter=max_iter)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter('always')
            model.fit(values, outcomes)
        if (model.alphas_.shape != (2,) or not np.allclose(model.alphas_, expected_alphas, rtol=1e-10, atol=1e-13)
                or np.any(model.coef_[:, 0] != 0)):
            raise RuntimeError('Coxnet did not return the prespecified null anchor and penalty')
        coef = model.coef_[:, 1]
        alpha = float(model.alphas_[1])
        adjusted = breslow_score(values, time, event, coef) - alpha * (1 - ratio) * coef
        active = coef != 0
        l1 = alpha * ratio
        residual = np.where(active, np.abs(adjusted - l1 * np.sign(coef)),
                            np.maximum(np.abs(adjusted) - l1, 0))
        error = float(np.max(residual) / null_threshold)
        messages = [str(warning.message) for warning in observed]
        numerical_warning = any(issubclass(warning.category, ConvergenceWarning)
                                or 'all coefficients are zero' in str(warning.message)
                                for warning in observed)
        if not np.isfinite(error):
            raise RuntimeError('Nonfinite Coxnet optimality residual')
        attempts.append({'tol': tol, 'max_iter': max_iter, 'warnings': messages,
                         'relative_kkt_residual': error})
        if not numerical_warning and active.any() and error <= recipe['relative_kkt_tolerance']:
            return model, {'alpha_max': float(model.alphas_[0]), 'alpha': alpha,
                           'l1_ratio': ratio, 'alpha_fraction': fraction,
                           'nonzero_genes': int(active.sum()), 'attempts': attempts}
    raise RuntimeError(f'Coxnet failed the fixed-penalty convergence check: {attempts}')


def replay(values, artifact):
    """Reconstruct the float32 feature transform and the float64 linear predictor."""
    with np.load(artifact, allow_pickle=False) as saved:
        values = np.asarray(values[:, saved['indices']], dtype=np.float32)
        values = np.where(np.isfinite(values), values, saved['medians'])
        values -= saved['mean'].astype(values.dtype)
        values /= saved['scale'].astype(values.dtype)
        return values.astype(np.float64) @ saved['coefficients'] - saved['offset']
