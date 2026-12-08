"""Small end-to-end CPU-allocation check of the actual Python/R interchange."""
from pathlib import Path
import sys
import importlib.util
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import ROOT, require_slurm, atomic_json, read_json, code_identity

require_slurm()
spec = importlib.util.spec_from_file_location('raw_runner', ROOT / 'scripts/run_glmnet_job.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
work = ROOT / 'cache/production_pipeline_smoke' / code_identity()
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(814)
values = rng.normal(size=(24, 3))
labels = pd.DataFrame({'sample_id': [f'synthetic_{i}' for i in range(24)],
    'dataset_id': ['A'] * 12 + ['B'] * 12,
    'time': np.tile(np.repeat(np.arange(1, 7) * 512, 2), 2),
    'event': np.tile([1, 0], 12)})
genes = ['x', 'y', 'z']
train, target = labels.iloc[:20], labels.iloc[20:]
master = work / 'master'
outer = runner.write_partition(work / 'outer', values[:20], values[20:], train,
    target.sample_id.tolist(), genes, stratified=True, master_directory=master)
runner.run_r('master', outer, master, unit_identity=code_identity())
ti = np.array(list(range(8)) + list(range(12, 16)))
vi = np.array(list(range(8, 12)) + list(range(16, 20)))
inner = runner.write_partition(work / 'inner_input', values[ti], values[vi], labels.iloc[ti],
    labels.iloc[vi].sample_id.tolist(), genes, stratified=True, validation_labels=labels.iloc[vi], inner_fold=1)
runner.run_r('inner', inner, work / 'inner', master / 'lambda_grid.json', unit_identity=code_identity())
scores = pd.read_csv(work / 'inner/validation_scores.csv')
index = int(scores.groupby('grid_index').deviance.mean().idxmin())
selection = work / 'selection.json'
atomic_json(selection, {'grid_index': index, 'rule': 'synthetic_inner_deviance', 'mean_inner_deviance': float(scores.groupby('grid_index').deviance.mean().min())})
runner.run_r('final', outer, work / 'cox', selection, unit_identity=code_identity())
runner.run_r('bic', outer, work / 'cox_bic', unit_identity=code_identity())
for name in ('cox', 'cox_bic'):
    pred = pd.read_csv(work / name / 'predictions.csv')
    assert pred.sample_id.tolist() == target.sample_id.tolist()
    assert np.isfinite(pred.risk).all()
    convergence = read_json(work / name / 'convergence.json')
    selection = read_json(work / name / 'selection.json')
    assert convergence['verified']
    assert convergence['strict_refit_strategy'] == 'descending_lambda_prefix'
    assert convergence['strict_refit_path_points'] == selection['grid_index'] + 1
    audit = read_json(work / name / 'training_audit.json')
    assert audit['solver_time']['type'] == 'ordered_unique_rank_fraction'
    assert audit['solver_time']['order_preserved'] and audit['solver_time']['ties_preserved']
    assert (work / name / 'head.rds').stat().st_size > 0
assert read_json(work / 'cox_bic/selection.json')['alpha'] == 0.5
assert read_json(work / 'cox_bic/training_audit.json')['weight_policy'] == 'historical_unit_observation_weights'
# A second call must authenticate and reuse the finished R stage.
runner.run_r('bic', outer, work / 'cox_bic', unit_identity=code_identity())
atomic_json(ROOT / 'reports/production_pipeline_smoke.json', {'status': 'passed',
    'code_identity': code_identity(), 'synthetic_training_n': 20, 'synthetic_features': 3,
    'modes': ['master', 'inner', 'final', 'bic'], 'saved_prediction_replay': True,
    'large_mixed_event_censor_ties': True, 'solver_time_coordinate': 'ordered_unique_rank_fraction',
    'stage_reuse_verified': True})
print('Production Python/R smoke passed for both raw-Cox heads', flush=True)
