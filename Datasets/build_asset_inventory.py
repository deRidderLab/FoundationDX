#!/usr/bin/env python3
"""Build a public checklist from the authenticated local benchmark manifests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


PACKAGE = Path(__file__).resolve().parents[1]
SURV = PACKAGE / 'survival_complete'
MUT = PACKAGE / 'mutation_tasks'
SAMPLE = re.compile(r'(?i)GSM\d{5,}|TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}')
COLUMNS = ['study', 'purpose', 'expected_path', 'source', 'access', 'bytes', 'sha256']


def read(path):
    return json.loads(path.read_text())


def record(path):
    with path.open('rb') as stream:
        return {'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}


def inventory(data_root):
    rows = []
    def add(study, purpose, path, source, access, item):
        if SAMPLE.search(str(path)) or SAMPLE.search(str(source)):
            raise ValueError(f'Patient/sample-level location in public inventory ({study}, {purpose})')
        rows.append(dict(zip(COLUMNS, (study, purpose, str(path), str(source), access, item['bytes'], item['sha256']))))

    def local(study, purpose, relative, source, access):
        add(study, purpose, relative, source, access, record((PACKAGE if access == "Git" else data_root) / relative))

    study = 'survival'
    for name in ('input_records.json', 'jobs.json'):
        local(study, 'Rebuild sealed survival runs', f'survival_complete/workflow/config/{name}',
              'Original staged M1000 benchmark; request the frozen file from its data custodian', 'authorized mirror')
    inputs = read(data_root / 'survival_complete/workflow/config/input_records.json')
    for item in inputs['files']:
        name = Path(item['path'])
        # Per-specimen raw names and other intermediate inputs remain listed in the restricted inventory above.
        if not (name.parts[0] == '..' or name.parts[0] == 'Datasets' and (
                len(name.parts) > 3 and name.parts[-2] in {'m1000', 'native'} or
                name.parts[-1] == 'clinical.csv' or name.parts[1] == 'references')):
            continue
        if SAMPLE.search(str(name)) or any(part.startswith('_') for part in name.parts):
            continue
        source = 'Registered TCGA expression, PFS labels and locked folds' if name.parts[0] == '..' else (
            'M1000 frozen reference inventory' if name.parts[1] == 'references' else
            f'{name.parts[1]} / {name.parts[2]} staged cohort; see workflow/config/datasets.json')
        add(study, 'Rebuild sealed survival runs', name, source, 'authorized mirror', item)
    skcm = read(SURV / 'workflow/config/tcga_skcm.json')
    add(study, 'Rebuild primary and metastatic SKCM', skcm['pfs']['path'], 'Registered TCGA SKCM PFS label release',
        'authorized mirror', skcm['pfs'])
    for role, item in skcm['sources'].items():
        name = Path(item['path']).name
        add(study, f'Rebuild SKCM {role} input', 'Datasets/PFS_TCGA/skcm_source_expression/' + name,
            'Registered TCGA SKCM ' + role + ' source in workflow/config/tcga_skcm.json', 'authorized source', item)
    active = read(SURV / 'provenance/current_results.json')
    audit = next(item for item in active['files'] if item['path'].endswith('/SKCM/cohort_audit.json'))
    add(study, 'Verify SKCM specimen composition', audit['path'], 'Current expanded-SKCM cohort audit',
        'authorized mirror', audit)
    for item in active['files']:
        if Path(item['path']).parent.as_posix() != 'survival_complete/reports':
            continue
        raw = item['path'].endswith('predictions.csv.gz')
        add(study, 'Verify held-out outcomes and scores' if raw else 'Verify aggregate results', item['path'],
            'Current results receipt', 'authorized mirror' if raw else 'Git', item)
    study = 'mutation'
    local(study, 'Restore the 27,667 authenticated benchmark inputs',
          'mutation_tasks/outputs/manifest/import_manifest.json', 'Original prepared mutation benchmark',
          'authorized mirror')
    imports = read(data_root / 'mutation_tasks/outputs/manifest/import_manifest.json')
    for key, item in imports['files'].items():
        if not key.startswith('inputs/'):
            continue
        add(study, 'Restore expression or mutation input', 'mutation_tasks/' + key,
            'Frozen TCGA expression panel' if key.startswith('inputs/tcga/cleaned') else
            'TCGA raw data collection / ' + Path(key).name,
            'authorized source', item)
    publication = read(MUT / 'outputs/manifest/release.json')
    for name in ('all_fold_metrics.csv', 'all_summary_long.csv', 'all_predictions.csv'):
        path = 'outputs/results/' + name
        raw = name == 'all_predictions.csv'
        add(study, 'Recompute held-out fold metrics' if raw else 'Verify the task summaries', 'mutation_tasks/' + path,
            'Mutation release receipt', 'authorized mirror' if raw else 'Git', publication['files'][path])
    for name, access in [('tasks/task_panel_top100.csv', 'Git'), ('folds/fold_assignments.csv', 'authorized mirror')]:
        local(study, 'Identify frozen tasks and folds', 'mutation_tasks/outputs/' + name,
              'Figure 2 source release / ' + name, access)
    return sorted(rows, key=lambda row: (row['study'], row['purpose'], row['expected_path']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=PACKAGE, help='Authorized hydrated repository root')
    args = parser.parse_args()
    writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(inventory(args.data_root))
