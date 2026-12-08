#!/usr/bin/env python3
"""Verify the frozen mutation benchmark or restore its original imported inputs from a local mirror."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
# Original import inventory used to seal the published run. It lists paths and hashes for 27,667 inputs.
IMPORT = Path('outputs/manifest/import_manifest.json')
IMPORT_SHA256 = '64f02f0e41a1e07b9cf6b6c87b613987a926709b0d3f42c372cf8e036eca41ce'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path, record):
    if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
        raise ValueError(f'File differs from the frozen release: {path}')
    return path


def verify(predictions):
    import pandas as pd
    from collect_results import summarize
    from protocol import KEYS, METHODS, N_CANCERS, N_TASKS, panel_and_folds, read_csv, validate_metrics
    from common import file_sha256

    receipt = json.loads((ROOT / 'outputs/manifest/release.json').read_text())
    if receipt['status'] != 'verified':
        raise ValueError('Missing verified release')
    def table(name):
        key = f'outputs/results/{name}.csv'
        return read_csv(check(ROOT / key, receipt['files'][key]))
    metrics = table('all_fold_metrics')
    summary = table('all_summary_long')
    panel_path = ROOT / 'outputs/tasks/task_panel_top100.csv'
    pins = json.loads((ROOT / 'config/import_pins.json').read_text())
    if file_sha256(panel_path) != pins['publication_files']['tasks/task_panel_top100.csv']:
        raise ValueError('The frozen panel changed')
    panel = read_csv(panel_path)
    tasks = set(panel.task_id)
    methods = {(model, head) for model, heads in METHODS.items() for head in heads}
    expected = {(model, head, task, fold) for model, head in methods for task in tasks for fold in range(1, 6)}
    observed_keys = set(map(tuple, metrics[KEYS].to_numpy()))
    if (len(tasks) != N_TASKS or panel.cancer.nunique() != N_CANCERS or panel.task_id.duplicated().any()
            or len(metrics) != len(expected) or observed_keys != expected):
        raise ValueError('The task panel, methods, or five-fold coverage changed')
    metadata = metrics.merge(panel[['task_id', 'cancer', 'target']], on='task_id', validate='many_to_one',
                             suffixes=('', '_panel'))
    if not (metadata.cancer.eq(metadata.cancer_panel) & metadata.target.eq(metadata.target_panel)).all():
        raise ValueError('Task metadata differ from the frozen panel')
    pd.testing.assert_frame_equal(summary.reset_index(drop=True), summarize(metrics).reset_index(drop=True),
                                  check_exact=False, rtol=0, atol=1e-12)
    support = int(metrics.n_test.sum())
    counts = {'fold_metric_rows': len(metrics), 'summary_rows': len(summary), 'prediction_rows': support}
    if counts != receipt['counts']:
        raise ValueError('Aggregate coverage differs from the release receipt')
    result = {'status': 'verified', 'tasks': len(tasks), 'cancers': panel.cancer.nunique(),
              'methods': len(methods), 'fold_metric_rows': len(metrics),
              'summary_rows': len(summary), 'prediction_support': support}
    if predictions:
        scores = table('all_predictions')
        _, folds = panel_and_folds()
        merged = scores.merge(folds[['task_id', 'fold', 'patient_id', 'y', 'cancer', 'target']],
                              on=['task_id', 'fold', 'patient_id'], how='left', validate='many_to_one',
                              suffixes=('', '_locked'))
        if (len(scores) != support or scores.duplicated([*KEYS, 'patient_id']).any()
                or not scores.probability.between(0, 1).all()
                or not all(merged[col].eq(merged[f'{col}_locked']).all() for col in ('y', 'cancer', 'target'))):
            raise ValueError('Held-out predictions disagree with the frozen folds')
        keyed = metrics.set_index(KEYS)
        groups = scores.groupby(KEYS, sort=False)
        if set(groups.indices) != set(keyed.index):
            raise ValueError('Missing or extraneous prediction groups')
        for identity, rows in groups:
            validate_metrics(keyed.loc[identity], rows, str(identity))
        result['verified_prediction_rows'] = len(scores)
    return result


def restore(mirror, dry_run):
    """The source is an authorized, already-staged mutation_tasks tree. It can live anywhere."""
    mirror = mirror.resolve(strict=True)
    if mirror == ROOT:
        raise ValueError('Select a separate mutation_tasks input mirror')
    receipt = mirror / IMPORT
    if sha(receipt) != IMPORT_SHA256:
        raise ValueError('Input mirror manifest differs from the sealed benchmark')
    records = json.loads(receipt.read_text())['files']
    pending = []
    for relative, record in records.items():
        name = Path(relative)
        source = mirror / name
        target = ROOT / name
        if name.is_absolute() or '..' in name.parts or target.resolve() != target or source.resolve() != source:
            raise ValueError(f'Unsafe input path: {relative}')
        if target.exists():
            check(target, record)
        elif not source.is_file() or source.stat().st_size != record['bytes']:
            raise ValueError(f'Missing or resized mirror input: {relative}')
        else:
            pending.append((source, target, record))
    if dry_run:
        return {'files': len(records), 'to_restore': len(pending), 'copy_bytes': sum(r['bytes'] for _, _, r in pending)}
    for source, target, record in pending:
        copy_verified(source, target, record)
    copy_verified(receipt, ROOT / IMPORT, {'bytes': receipt.stat().st_size, 'sha256': IMPORT_SHA256})
    return {'verified_existing': len(records) - len(pending), 'restored': len(pending), 'manifest': str(IMPORT)}


def copy_verified(source, target, record):
    if target.resolve() != target or source.resolve() != source:
        raise ValueError(f'Linked path in authenticated import: {source}, {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        check(target, record)
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.restore-', delete=False) as helper:
        temporary = Path(helper.name)
    try:
        shutil.copyfile(source, temporary)
        check(temporary, record)
        try:
            os.link(temporary, target)
        except FileExistsError:
            check(target, record)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    verification = commands.add_parser('verify', help='Verify public fold metrics against the published task summaries')
    verification.add_argument('--predictions', action='store_true', help='Also verify authorized predictions and folds')
    recovery = commands.add_parser('restore', help='Install frozen inputs from an authorized mutation_tasks mirror')
    recovery.add_argument('--mirror', type=Path, required=True)
    recovery.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.predictions) if args.command == 'verify' else restore(args.mirror, args.dry_run), indent=2))
