"""Nested selection and saved-head replay with complete Breslow risk sets."""
from pathlib import Path
from itertools import product
import gc
import json
import numpy as np
import pandas as pd
from .core import ROOT, config, seed_everything, atomic_json, digest, complete, is_complete, sha256, software_versions
from .splits import inner_plan
from vendor.survival import BilinearCox, LinearCox, BulkRNABERTMLPCox, fit_full_batch_cox, predict_risk, concordance_index


def safe(value):
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def grid(head, job):
    if head == 'bilinear':
        return [{'rank': r, 'lr': .0003, 'l2': 0., 'epochs': 10} for r in config()['bilinear']['ranks']]
    if job['family'] == 'bulkrnabert':
        if job['branch'] == 'tcga':
            return [{'lr': lr, 'l2': l2, 'epochs': 40} for lr, l2 in product([.0003, .001], [.0001, .001, .01])]
        c = config()['baseline_training']
        return [{'lr': lr, 'l2': l2, 'epochs': epochs}
                for lr, l2, epochs in product(c['bert_lr'], c['bert_l2'], c['bert_epochs'])]
    return [{'lr': .001, 'l2': l2, 'epochs': 40} for l2 in config()['pooled']['l2']]


def build(head, params, values, seed, job, *, gene_projection=None):
    seed_everything(seed)
    if head == 'bilinear':
        if gene_projection is not None:
            return BilinearCox.build(values.shape[1], gene_projection.shape[1], params['rank'],
                                     gene_projection=gene_projection)
        return BilinearCox.build(values.shape[1], values.shape[2], params['rank'])
    if job['family'] == 'bulkrnabert':
        if job['branch'] == 'tcga':
            import torch.nn as nn
            class TCGAHead(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(256, 512), nn.SELU(), nn.Linear(512, 256), nn.SELU(), nn.Linear(256, 1))
                def forward(self, x):
                    return self.net(x).squeeze(-1)
            return TCGAHead()
        return BulkRNABERTMLPCox.build(values.shape[1])
    return LinearCox.build(values.shape[1])


def fit_transform(train, valid, *, raw=False, max_genes=0):
    """Save enough training-only feature preprocessing to score a new cohort."""
    a, b = np.asarray(train, np.float64), np.asarray(valid, np.float64)
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError('Infinite head input')
    indices = np.arange(a.shape[1])
    if raw:
        with np.errstate(invalid='ignore'):
            fraction = np.isfinite(a).mean(axis=0)
            variance = np.nanvar(a, axis=0)
        indices = np.flatnonzero((fraction >= .25) & np.isfinite(variance) & (variance > 1e-8))
        if max_genes and len(indices) > max_genes:
            indices = indices[np.argsort(-variance[indices], kind='stable')[:max_genes]]
        if not len(indices):
            raise ValueError('No eligible raw-expression features in training partition')
        a, b = a[:, indices], b[:, indices]
        medians = np.nanmedian(a, axis=0)
        a = np.where(np.isfinite(a), a, medians)
        b = np.where(np.isfinite(b), b, medians)
    else:
        medians = np.zeros(len(indices))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Nonfinite pooled features')
    from sklearn.preprocessing import StandardScaler
    fitted_scaler = StandardScaler().fit(a)
    mean, scale = fitted_scaler.mean_, fitted_scaler.scale_
    contract = {'kind': 'training_only_raw_filter_median_scaler' if raw else 'training_only_pooled_scaler',
                'source_width': int(train.shape[1]), 'indices': indices.tolist(),
                'medians': medians.tolist(), 'mean': mean.tolist(), 'scale': scale.tolist(),
                'n_training': len(a), 'maximum_genes': max_genes}
    return ((a - mean) / scale).astype(np.float32), ((b - mean) / scale).astype(np.float32), contract


def apply_transform(values, contract):
    if contract is None:
        return values
    if values.shape[1] != contract['source_width']:
        raise ValueError('Scoring feature schema differs from fitted preprocessing')
    a = np.asarray(values[:, contract['indices']], np.float64)
    if contract['kind'].startswith('training_only_raw'):
        a = np.where(np.isfinite(a), a, np.asarray(contract['medians']))
    result = ((a - np.asarray(contract['mean'])) / np.asarray(contract['scale'])).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite saved-transform scoring features')
    return result


def head_inputs(head, train, valid, job):
    if job['family'] == 'penalized_cox':
        raise RuntimeError('Retired raw L2 head: use the CPU glmnet runner')
    if job['family'] == 'random_projection':
        return train['expression'], valid['expression'], None
    key = 'tokens' if head == 'bilinear' else (head if job['family'] == 'm1000' else 'features')
    a, b = train[key], valid[key]
    if head == 'bilinear' or job['family'] == 'bulkrnabert':
        return a, b, None
    return fit_transform(a, b)


def validation_scores(labels, risk, stratified):
    if not np.isfinite(risk).all():
        raise ValueError('Nonfinite validation risk')
    groups = sorted(labels.dataset_id.unique()) if stratified else ['pooled']
    result = {}
    for group in groups:
        ix = np.flatnonzero(labels.dataset_id.to_numpy() == group) if stratified else np.arange(len(labels))
        result[group] = concordance_index(labels.time.to_numpy()[ix], labels.event.to_numpy()[ix], risk[ix])
    return result


def fit_unit(job, labels, test_ids, provider, out, identity, device, fold=0, *, gene_projection=None):
    if job['family'] not in {'m1000', 'bulkrnabert', 'bulkformer', 'random_projection'}:
        raise RuntimeError('This trainer supports frozen representation families')
    if (job['family'] == 'random_projection') != (gene_projection is not None):
        raise ValueError('The random-projection head requires its fixed gene map')
    if gene_projection is not None and job['heads'] != ['bilinear']:
        raise ValueError('Expected one bilinear head for random projection')
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids, test_ids = labels.sample_id.astype(str).tolist(), list(test_ids)
    if len(set(ids)) != len(ids) or set(ids) & set(test_ids):
        raise ValueError('Duplicate or overlapping training/test sample IDs')
    head_ids = {h: digest({'unit': identity, 'head': h, 'fold': fold, 'train': ids, 'test': test_ids}) for h in job['heads']}
    active = [h for h in job['heads'] if not is_complete(out / h, head_ids[h])]
    if not active:
        return
    started = out / 'started.json'
    if started.exists() and json.loads(started.read_text())['identity'] != identity:
        raise RuntimeError('Partial fit belongs to different code/inputs; create a new version')
    atomic_json(started, {'identity': identity})
    plans = inner_plan(labels, job)
    stratified = job['branch'] == 'lodo'
    scores = {h: {i: [] for i in range(len(grid(h, job)))} for h in active}
    trials = {h: [] for h in active}
    plan_audit = []
    for number, ti, vi in plans:
        tid, vid = [ids[i] for i in ti], [ids[i] for i in vi]
        plan_audit.append({'inner_fold': number, 'train_ids': tid, 'validation_ids': vid,
            'validation_datasets': sorted(labels.iloc[vi].dataset_id.unique()),
            'validation_groups': sorted(labels.iloc[vi].lodo_group_id.unique())})
        train, valid, audit, temporary = provider.pair(tid, vid, f'fold{fold}_inner{number}')
        for head in active:
            a, b, scaler = head_inputs(head, train, valid, job)
            for gi, params in enumerate(grid(head, job)):
                seed = config()['inner_seed'] + gi * 1000 + number
                model = build(head, params, a, seed, job, gene_projection=gene_projection)
                model, history = fit_full_batch_cox(a, labels.event.to_numpy()[ti], labels.time.to_numpy()[ti],
                    model=model, lr=params['lr'], epochs=params['epochs'], l2=params['l2'], device=device, seed=seed,
                    strata=labels.dataset_id.to_numpy()[ti] if stratified else None)
                risk = predict_risk(model, b, device=device, chunk_size=16)
                per_dataset = validation_scores(labels.iloc[vi], risk, stratified)
                # Flatten dataset scores, so protected folds containing two datasets
                # do not underweight either dataset during hyperparameter selection.
                scores[head][gi].extend(per_dataset.values())
                trials[head].append(safe({'inner_fold': number, 'grid_index': gi, 'params': params, 'seed': seed,
                    'dataset_cindices': per_dataset, 'history': history, 'input_audit': audit,
                    'scaler': scaler, 'train_ids': tid, 'validation_ids': vid}))
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del a, b, scaler
        del train, valid
        gc.collect()
        provider.cleanup(temporary)
    selected = {}
    for head in active:
        means = []
        for gi in range(len(grid(head, job))):
            values = np.asarray(scores[head][gi], float)
            means.append(float(values.mean()) if len(values) and np.isfinite(values).all() else -np.inf)
        if not np.isfinite(max(means)):
            raise ValueError(f'No candidate has complete finite inner scores: {head}')
        gi = int(np.argmax(means))
        selected[head] = grid(head, job)[gi], means[gi]
    train, test, audit, temporary = provider.pair(ids, test_ids, f'fold{fold}_outer')
    for head in active:
        directory = out / head
        directory.mkdir(parents=True, exist_ok=True)
        params, inner_score = selected[head]
        a, b, scaler = head_inputs(head, train, test, job)
        seed = config()['final_seed'] + (fold if job['branch'] == 'tcga' else 0)
        epochs = params['epochs']
        if job['branch'] == 'external' and head == 'bilinear':
            epochs = config()['bilinear']['final_epochs_external']
        model = build(head, params, a, seed, job, gene_projection=gene_projection)
        model, history = fit_full_batch_cox(a, labels.event.to_numpy(), labels.time.to_numpy(), model=model,
            lr=params['lr'], epochs=epochs, l2=params['l2'], device=device, seed=seed,
            strata=labels.dataset_id.to_numpy() if stratified else None)
        target = directory / 'head.pt'
        temporary_head = directory / '.head.partial.pt'
        torch.save(model.state_dict(), temporary_head)
        temporary_head.replace(target)
        frozen_hash = sha256(target)
        risk = predict_risk(model, b, device=device, chunk_size=16)
        replay = build(head, params, a, seed, job, gene_projection=gene_projection).to(device)
        replay.load_state_dict(torch.load(target, map_location=device, weights_only=True), strict=True)
        np.testing.assert_allclose(risk, predict_risk(replay, b, device=device, chunk_size=16), rtol=1e-6, atol=1e-6)
        if sha256(target) != frozen_hash or not np.isfinite(risk).all():
            raise RuntimeError('Frozen-head replay identity or risk failed')
        pd.DataFrame({'sample_id': test_ids, 'risk': risk, 'fold': fold}).to_csv(directory / 'predictions.csv', index=False)
        metadata = {'job': job, 'head': head, 'fold': fold, 'train_ids': ids, 'test_ids': test_ids,
            'selected': params, 'inner_cindex': inner_score, 'inner_fold_plan': plan_audit,
            'history': history, 'final_seed': seed, 'final_epochs': epochs, 'scaler': scaler,
            'input_audit': audit, 'head_sha256': frozen_hash, 'frozen_encoder': True,
            'loss_id': 'breslow_event_mean_v1', 'prediction_replay': True, 'test_outcomes_used_for_fitting': False,
            'n_training': len(labels), 'training_events': int(labels.event.sum()),
            'feature_gene_order': None}
        metadata['software_versions'] = software_versions()
        atomic_json(directory / 'fit_meta.json', safe(metadata))
        atomic_json(directory / 'selection_trials.json', safe(trials[head]))
        complete(directory, head_ids[head], [directory / n for n in ('head.pt', 'predictions.csv', 'fit_meta.json', 'selection_trials.json')])
        print(f'Completed {job["job_id"]}/{head}/fold{fold}: n_test={len(test_ids)}', flush=True)
        del model, replay, a, b, scaler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del train, test
    gc.collect()
    provider.cleanup(temporary)


def score_saved_head(job, head, fit_directory, provider, train_ids, test_ids, destination, device, prepared_features=None):
    """Score an additional input route using the same already-fitted TCGA head."""
    import torch
    fit_directory, destination = Path(fit_directory), Path(destination)
    metadata = json.loads((fit_directory / 'fit_meta.json').read_text())
    if list(train_ids) != metadata['train_ids'] or sha256(fit_directory / 'head.pt') != metadata['head_sha256']:
        raise RuntimeError('External scoring training identity differs from frozen head')
    train, test, audit, temporary = (provider.pair(train_ids, test_ids, 'frozen_external_scoring')
                                    if prepared_features is None else prepared_features)
    key = 'tokens' if head == 'bilinear' else (head if job['family'] == 'm1000' else 'features')
    values = apply_transform(test[key], metadata['scaler'])
    model = build(head, metadata['selected'], values, metadata['final_seed'], job).to(device)
    model.load_state_dict(torch.load(fit_directory / 'head.pt', map_location=device, weights_only=True), strict=True)
    risk = predict_risk(model, values, device=device, chunk_size=16)
    if not np.isfinite(risk).all() or sha256(fit_directory / 'head.pt') != metadata['head_sha256']:
        raise RuntimeError('Invalid external frozen-head predictions')
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'sample_id': list(test_ids), 'risk': risk, 'fold': 0}).to_csv(destination / 'predictions.csv', index=False)
    atomic_json(destination / 'score_meta.json', {'head_sha256': metadata['head_sha256'],
        'fit_directory': str(fit_directory.relative_to(ROOT)), 'test_ids': list(test_ids), 'input_audit': audit,
        'target_outcomes_used': False, 'new_fit_performed': False})
    if prepared_features is None:
        provider.cleanup(temporary)
    del train, test, values, model
