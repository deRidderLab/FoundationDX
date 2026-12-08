#!/usr/bin/env python3
"""Inspect the collected survival benchmark or launch a fresh reproduction."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

import coxnet_design
import coxnet_publication
import random_projection_design
import random_projection_publication
import transfer_design
import skcm_design


WORKFLOW = Path(__file__).resolve().parent
ROOT = WORKFLOW.parent
PACKAGE = ROOT.parent
TERMINAL = {
    'BOOT_FAIL', 'CANCELLED', 'COMPLETED', 'DEADLINE', 'FAILED', 'NODE_FAIL',
    'OUT_OF_MEMORY', 'PREEMPTED', 'TIMEOUT',
}


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}-')
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write('\n')
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def run_directory(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,62}', name):
        raise ValueError('Run ID must be 1–63 letters, digits, dots, underscores or hyphens')
    directory = ROOT / 'runs' / name
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError('Run directories must be real directories under survival_complete/runs')
    return directory


def inputs(config_dir):
    if not (config_dir / 'jobs.json').is_file():
        raise FileNotFoundError(f'Restore the controlled fold and job manifest at {config_dir / "jobs.json"}. '
                                'See survival_complete/PAPER_RELEASE.md.')
    return read(config_dir / 'jobs.json'), read(config_dir / 'run.json')


def template_inputs(design):
    config_dir = WORKFLOW / 'config'
    jobs, settings = inputs(config_dir)
    if design == coxnet_design.DESIGN:
        return coxnet_design.template(jobs, settings, read(config_dir / 'tcga_external.json'))
    if design == random_projection_design.DESIGN:
        return random_projection_design.template(jobs, settings, read(config_dir / 'tcga_external.json'))
    if design == transfer_design.DESIGN:
        return transfer_design.jobs_for(read(config_dir / 'tcga_external.json')), transfer_design.settings_for(settings)
    if design == skcm_design.DESIGN:
        return skcm_design.jobs_for(jobs), skcm_design.settings_for(settings)
    return jobs, settings


def split_jobs(jobs, settings):
    profiles = settings['gpu_profiles']
    if set(profiles) != {'small', 'large'}:
        raise ValueError('Expected small and large GPU profiles')
    requests = {'small': ('gpu:2g.20gb:1', 8, {'m1000', 'bulkformer'}),
                'large': ('gpu:7g.79gb:1', 3, {'bulkrnabert'})}
    family_lanes = {'penalized_cox': 'raw'}
    for name, (gres, limit, families) in requests.items():
        profile = profiles[name]
        if (profile['gres'] != gres or profile['max_concurrent_jobs'] != limit
                or set(profile['families']) != families):
            raise ValueError(f'Unexpected allocation or job routing for {name}')
        family_lanes.update({family: name for family in families})
    lanes = {k: [] for k in ('small', 'large', 'raw')}
    transfer = settings.get('design') == transfer_design.DESIGN
    skcm = settings.get('design') == skcm_design.DESIGN
    expected = {'small': 18, 'large': 6, 'raw': 6} if transfer else {'small': 276, 'large': 66, 'raw': 41}
    if skcm:
        expected = skcm_design.COUNTS
        if jobs != skcm_design.jobs_for(jobs):
            raise ValueError('The isolated SKCM job list changed')
    count = sum(expected.values())
    if len(jobs) != count or len({j['job_id'] for j in jobs}) != count:
        raise ValueError(f'Expected {count} unique benchmark jobs')
    for index, job in enumerate(jobs):
        lane = family_lanes[job['family']]
        if lane == 'raw' and ((job['branch'] == 'tcga') != skcm or job['heads'] != ['cox', 'cox_bic']):
            raise ValueError(f'Unexpected raw Cox job {index}')
        lanes[lane].append(index)
    if {name: len(group) for name, group in lanes.items()} != expected:
        raise ValueError('Job counts differ from the final benchmark')
    pilots = settings['raw_pilot_indices']
    if (transfer or skcm) and pilots:
        raise ValueError('Scoped designs share one CPU fit array')
    if not (transfer or skcm) and (len(pilots) != 4 or not set(pilots) <= set(lanes['raw'])
                         or {jobs[index]['task'] for index in pilots} != set(transfer_design.TASKS)):
        raise ValueError('Expected one raw pilot per external or LODO task')
    if settings['raw_concurrency'] != 20:
        raise ValueError('Expected a 20-job raw fit limit')
    return lanes


def array_spec(indices, limit):
    groups = []
    for index in sorted(indices):
        if groups and index == groups[-1][1] + 1:
            groups[-1][1] = index
        else:
            groups.append([index, index])
    return ','.join(str(a) if a == b else f'{a}-{b}' for a, b in groups) + f'%{limit}'


@dataclass(frozen=True)
class Stage:
    name: str
    worker: str
    partition: str
    cpus: int
    memory: str
    limit: str
    depends: tuple[str, ...] = ()
    profile: str | None = None
    indices: tuple[int, ...] = ()
    concurrent: int = 1


def stages(jobs, settings, missing=None, missing_combat=None):
    if settings.get('design') == random_projection_design.DESIGN:
        random_projection_design.validate(jobs, settings)
        pending = set(range(len(jobs))) if missing is None else set(missing)
        pilots = tuple(index for index in settings['projection_pilot_indices'] if index in pending)
        remaining = tuple(sorted(pending - set(pilots)))
        graph = [Stage('projection_prepare', 'projection_prepare', 'cpu', 2, '8G', '02:00:00')]
        if pilots:
            graph.append(Stage('projection_pilots', 'projection_fit', 'cpu', 2, '8G', '04:00:00',
                               (graph[-1].name,), indices=pilots, concurrent=len(pilots)))
        if remaining:
            graph.append(Stage('projection_fits', 'projection_fit', 'cpu', 2, '8G', '04:00:00',
                               (graph[-1].name,), indices=remaining, concurrent=random_projection_design.CONCURRENCY))
        graph.append(Stage('projection_collect', 'projection_collect', 'cpu', 2, '16G', '04:00:00',
                           (graph[-1].name,)))
        return graph
    if settings.get('design') == coxnet_design.DESIGN:
        coxnet_design.validate(jobs, settings)
        pending = set(range(len(jobs))) if missing is None else set(missing)
        pilots = tuple(i for i in settings['raw_pilot_indices'] if i in pending)
        remaining = tuple(sorted(pending - set(pilots)))
        graph = [Stage('coxnet_prepare', 'coxnet_prepare', 'cpu', 1, '8G', '02:00:00')]
        if pilots:
            graph.append(Stage('coxnet_pilots', 'coxnet_fit', 'cpu', 1, '32G', '08:00:00',
                               ('coxnet_prepare',), indices=pilots, concurrent=4))
        if remaining:
            # Apply the current scheduling cap to resumed, sealed runs too.
            graph.append(Stage('coxnet_fits', 'coxnet_fit', 'cpu', 1, '32G', '08:00:00',
                               (graph[-1].name,), indices=remaining, concurrent=coxnet_design.CPU_CONCURRENCY))
        graph.append(Stage('coxnet_collect', 'coxnet_collect', 'cpu', 2, '32G', '06:00:00',
                           (graph[-1].name,)))
        return graph
    lanes = split_jobs(jobs, settings)
    skcm = settings.get('design') == skcm_design.DESIGN
    pending = set(range(len(jobs))) if missing is None else set(missing)
    result = [Stage('prepare', 'prepare', 'cpu', 8, '64G', '24:00:00')]
    all_fits = ['prepare']
    ready = 'prepare'
    if settings.get('design') == transfer_design.DESIGN:
        corrections = tuple(range(len(transfer_design.combat_slots()))) if missing_combat is None else tuple(missing_combat)
        if corrections:
            result.append(Stage('combat', 'combat', 'cpu', 4, '64G', '24:00:00', ('prepare',),
                                indices=corrections, concurrent=4))
            all_fits.append('combat')
            ready = 'combat'
    for profile in ('small', 'large'):
        indices = tuple(i for i in lanes[profile] if i in pending)
        if not indices:
            continue
        smoke, fits = f'smoke_{profile}', f'fits_{profile}'
        compact = skcm and profile == 'small'
        memory = '32G' if compact else '220G'
        fit_limit = '04:00:00' if compact else '96:00:00'
        result.append(Stage(smoke, 'smoke', 'gpu', 8, memory, '04:00:00', (ready,), profile))
        result.append(Stage(fits, 'gpu', 'gpu', 8, memory, fit_limit, (smoke,), profile,
                            indices, min(len(indices), settings['gpu_profiles'][profile]['max_concurrent_jobs'])
                            if skcm else settings['gpu_profiles'][profile]['max_concurrent_jobs']))
        all_fits.append(fits)
    pilot_indices = settings['raw_pilot_indices']
    pilot = tuple(i for i in pilot_indices if i in pending)
    remaining = tuple(i for i in lanes['raw'] if i in pending and i not in pilot_indices)
    if pilot:
        result.append(Stage('raw_pilots', 'raw', 'cpu', 4, '64G', '48:00:00', (ready,),
                            indices=pilot, concurrent=settings['raw_concurrency']))
        all_fits.append('raw_pilots')
    if remaining:
        result.append(Stage('raw_fits', 'raw', 'cpu', 4, '64G', '48:00:00',
                            ('raw_pilots',) if pilot else (ready,), indices=remaining,
                            concurrent=1 if skcm else settings['raw_concurrency']))
        all_fits.append('raw_fits')
    collector = (4, '32G', '06:00:00') if skcm else (16, '180G', '48:00:00')
    result.append(Stage('collect', 'collect', 'cpu', *collector, tuple(all_fits)))
    return result


def run_job_prefix(run):
    return f'm1000_survival_{digest(str(run))[:12]}_'


def public_schedules():
    """Derive the Slurm graphs from the authenticated full study designs, excluding patient rosters."""
    if not (WORKFLOW / 'config/jobs.json').is_file():
        preview = read(WORKFLOW / 'public_schedules.json')
        if sha256(WORKFLOW / 'config/run.json') != preview['run_sha256']:
            raise RuntimeError('The public Slurm schedule and resource configuration differ')
        return preview
    output = {}
    for design in ('benchmark', transfer_design.DESIGN, skcm_design.DESIGN,
                   coxnet_design.DESIGN, random_projection_design.DESIGN):
        jobs, settings = template_inputs(design)
        output[design] = [asdict(stage) for stage in stages(jobs, settings)]
    return {'jobs_sha256': sha256(WORKFLOW / 'config/jobs.json'),
            'run_sha256': sha256(WORKFLOW / 'config/run.json'), 'designs': output}


def command(run, stage, ids, settings):
    export = f'ALL,M1000_COMPLETE_ROOT={run}'
    if stage.profile:
        export += f',M1000_GPU_PROFILE={stage.profile}'
    args = ['sbatch', '--parsable', f'--job-name={run_job_prefix(run)}{stage.name}',
            f'--partition={stage.partition}', f'--cpus-per-task={stage.cpus}',
            f'--mem={stage.memory}', f'--time={stage.limit}', f'--chdir={run}',
            f'--output={run}/logs/{stage.name}_%A_%a.out',
            f'--error={run}/logs/{stage.name}_%A_%a.err', f'--export={export}']
    if stage.profile:
        args.append('--gres=' + settings['gpu_profiles'][stage.profile]['gres'])
    if stage.indices:
        args.append('--array=' + array_spec(stage.indices, stage.concurrent))
    if stage.depends:
        args.append('--kill-on-invalid-dep=yes')
        args.append('--dependency=afterok:' + ':'.join(ids.get(name, f'<{name}>') for name in stage.depends))
    return args + [str(run / 'slurm/worker.sh'), stage.worker]


def source_files(design=None):
    files = {}
    for part in ('common', 'scripts', 'vendor', 'tests', 'slurm'):
        directory = WORKFLOW / 'runtime' / part
        if not directory.is_dir() or directory.is_symlink():
            raise RuntimeError(f'Missing runtime template {directory}')
        for path in sorted(directory.rglob('*')):
            if path.suffix in {'.py', '.R', '.sh', '.json'}:
                files[str(path.relative_to(directory.parent))] = path
    for path in sorted((WORKFLOW / 'config').glob('*.json')):
        files[f'config/{path.name}'] = path
    files['scripts/build_browse.py'] = WORKFLOW / 'browse.py'
    files['common/transfer_design.py'] = WORKFLOW / 'transfer_design.py'
    files['common/skcm_design.py'] = WORKFLOW / 'skcm_design.py'
    if design == skcm_design.DESIGN:
        files['scripts/publish_skcm_entry.py'] = WORKFLOW / 'skcm_publication.py'
    if design == coxnet_design.DESIGN:
        files['common/coxnet_publication.py'] = WORKFLOW / 'coxnet_publication.py'
    else:
        for name in ('common/coxnet_model.py', 'scripts/run_coxnet.py', 'scripts/collect_coxnet.py'):
            files.pop(name, None)
    if design == random_projection_design.DESIGN:
        files['common/random_projection_design.py'] = WORKFLOW / 'random_projection_design.py'
        files['common/random_projection_publication.py'] = WORKFLOW / 'random_projection_publication.py'
    else:
        for name in ('common/random_projection.py', 'scripts/run_random_projection.py',
                     'scripts/collect_random_projection.py', 'tests/test_random_projection.py'):
            files.pop(name, None)
    if any(path.is_symlink() or not path.is_file() for path in files.values()):
        raise RuntimeError('Runtime snapshot contains missing files or symlinks')
    return files


def snapshot(run, design=None):
    files = source_files(design)
    stage = Path(tempfile.mkdtemp(prefix=f'.{run.name}-', dir=run.parent))
    try:
        for name, source in files.items():
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if design == transfer_design.DESIGN:
            config_dir = stage / 'config'
            contract = read(config_dir / 'tcga_external.json')
            atomic_json(config_dir / 'jobs.json', transfer_design.jobs_for(contract))
            atomic_json(config_dir / 'run.json', transfer_design.settings_for(read(config_dir / 'run.json')))
            inventory = config_dir / 'input_records.json'
            atomic_json(inventory, transfer_design.input_records_for(read(inventory)))
        if design == skcm_design.DESIGN:
            config_dir = stage / 'config'
            contract = read(config_dir / 'tcga_skcm.json')
            atomic_json(config_dir / 'jobs.json', skcm_design.jobs_for(read(config_dir / 'jobs.json')))
            atomic_json(config_dir / 'run.json', skcm_design.settings_for(read(config_dir / 'run.json')))
            inventory = config_dir / 'input_records.json'
            atomic_json(inventory, skcm_design.input_records_for(read(inventory), contract))
        generated = []
        if design == coxnet_design.DESIGN:
            jobs, settings = template_inputs(design)
            sources, records = coxnet_design.build_sources(ROOT, jobs)
            for name, value in (('jobs', jobs), ('run', settings), ('input_records', records),
                                ('coxnet_sources', sources)):
                relative = f'config/{name}.json'
                atomic_json(stage / relative, value)
                generated.append(relative)
        if design == random_projection_design.DESIGN:
            jobs, settings = template_inputs(design)
            sources, records = random_projection_design.build_sources(ROOT, jobs)
            for name, value in (('jobs', jobs), ('run', settings), ('input_records', records),
                                ('random_projection_sources', sources)):
                relative = f'config/{name}.json'
                atomic_json(stage / relative, value)
                generated.append(relative)
        # Freeze the requested interpreters in a new run's seal. Resumes use the original snapshot.
        config_path = stage / 'config/run.json'
        config = read(config_path)
        overrides = {key: os.environ['M1000_SURVIVAL_' + key.upper()]
                     for key in ('python', 'rscript', 'jax_python', 'bulkformer_python')
                     if os.environ.get('M1000_SURVIVAL_' + key.upper())}
        if overrides:
            config.update(overrides)
            atomic_json(config_path, config)
        for name in ('provenance', 'cache', 'logs'):
            (stage / name).mkdir()
        hashes = {name: sha256(stage / name) for name in sorted(set(files) | set(generated))}
        atomic_json(stage / 'provenance/launch_seal.json', {
            'schema': 'm1000_survival_launch_v1', 'run_id': run.name, 'files': hashes,
            'identity': digest(hashes),
        })
        stage.rename(run)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def check_seal(run):
    seal = read(run / 'provenance/launch_seal.json')
    if (seal.get('schema') != 'm1000_survival_launch_v1'
            or seal['run_id'] != run.name or seal['identity'] != digest(seal['files'])):
        raise RuntimeError('Run seal identity changed')
    actual = {str(p.relative_to(run)): p for folder in ('common', 'scripts', 'vendor', 'tests', 'slurm', 'config')
              for p in (run / folder).rglob('*') if p.suffix in {'.py', '.R', '.sh', '.json'}}
    if set(actual) != set(seal['files']):
        raise RuntimeError('Run snapshot file set changed')
    for name, path in actual.items():
        if path.is_symlink() or not path.resolve().is_relative_to(run) or sha256(path) != seal['files'][name]:
            raise RuntimeError(f'Run snapshot changed: {name}')
    return seal['identity']


def missing_outputs(run, jobs):
    missing = []
    for index, job in enumerate(jobs):
        marker = run / job.get('view', job['task']) / 'outputs' / job['job_id'] / 'complete.json'
        if not marker.exists():
            missing.append(index)
        else:
            receipt = read(marker)
            if receipt.get('status') != 'complete' or receipt.get('job') != job:
                raise RuntimeError(f'Conflicting output receipt for {job["job_id"]}')
    # Preparation authenticates existing markers against the sealed run before
    # any dependent worker starts. This preview only decides which slots need work.
    return missing


def missing_corrections(run, settings):
    if settings.get('design') != transfer_design.DESIGN:
        return None
    missing = []
    for index, (task, panel) in enumerate(transfer_design.combat_slots()):
        marker = run / 'combat' / task / panel / 'complete.json'
        if not marker.exists():
            missing.append(index)
        elif read(marker).get('status') != 'complete':
            raise RuntimeError(f'Invalid shared ComBat receipt for {task}/{panel}')
    return missing


def ensure_prior_jobs_terminal(run, attempts):
    queue = subprocess.check_output(['squeue', '-h', '-u', getpass.getuser(), '-o', '%i|%j|%T'], text=True)
    job_ids = {job_id for attempt in attempts for job_id in attempt['jobs'].values()}
    active = [line for line in queue.splitlines() if (
        line.split('|')[0].split('_')[0] in job_ids or line.split('|')[1].startswith(run_job_prefix(run)))]
    if active:
        raise RuntimeError('Run still has active jobs: ' + ', '.join(active))
    if not job_ids:
        return
    accounting = subprocess.check_output(['sacct', '-j', ','.join(sorted(job_ids)), '-X', '-n', '-P',
                                          '--format=JobID%160,State%48'], text=True)
    observed = set()
    for line in accounting.splitlines():
        allocation, state = line.split('|')
        observed.add(allocation.split('_')[0])
        if state.split(' by ', 1)[0] not in TERMINAL:
            raise RuntimeError(f'Nonterminal prior Slurm allocation: {line}')
    if observed != job_ids:
        raise RuntimeError('Incomplete prior Slurm accounting; cannot confirm an idle run')


def train(args):
    run = run_directory(args.run_id)
    if run.exists() and not run.is_dir():
        raise ValueError(f'Conflicting path at {run}')
    if args.resume != run.is_dir():
        raise ValueError('Use --resume for an existing sealed run or select a new run ID')
    design = getattr(args, 'design', None)
    if not args.submit and not args.resume and not (WORKFLOW / 'config/jobs.json').is_file():
        preview = public_schedules()
        settings = read(WORKFLOW / 'config/run.json')
        for item in preview['designs'][design or 'benchmark']:
            print(shlex.join(command(run, Stage(**item), {}, settings)))
        return
    if args.resume:
        jobs, settings = inputs(run / 'config')
        if design and design != settings.get('design', 'benchmark'):
            raise ValueError('Requested design differs from the sealed run')
    else:
        jobs, settings = template_inputs(design)
    if not args.submit:
        if args.resume:
            check_seal(run)
        missing = missing_outputs(run, jobs) if args.resume else None
        corrections = missing_corrections(run, settings) if args.resume else None
        for stage in stages(jobs, settings, missing, corrections):
            print(shlex.join(command(run, stage, {}, settings)))
        return
    release = read(ROOT / 'provenance/release.json')
    if release.get('status') != 'complete':
        raise RuntimeError('The canonical survival benchmark has not been consolidated')
    if (settings.get('design') == skcm_design.DESIGN
            and not (run / 'provenance/cpu_gate.json').exists()):
        skcm_config = run / 'config/tcga_skcm.json' if args.resume else WORKFLOW / 'config/tcga_skcm.json'
        skcm_design.check_source_sizes(PACKAGE, read(skcm_config))
    run.parent.mkdir(exist_ok=True)
    with (run.parent / '.launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume != run.is_dir():
            raise RuntimeError('Run location changed during submission')
        if settings.get('design') == random_projection_design.DESIGN and random_projection_publication.active(ROOT):
            raise RuntimeError('A verified random-projection result is already active')
        if not args.resume:
            ensure_prior_jobs_terminal(run, [])
            snapshot(run, design=design)
        identity = check_seal(run)
        if (run / 'provenance/release.json').exists():
            # A collector interrupted between the run receipt and active pointer
            # can resume publication from the sealed views.
            pending_pointer = (args.resume and settings.get('design') == coxnet_design.DESIGN
                               and coxnet_publication.active(ROOT) is None)
            pending_pointer |= args.resume and settings.get('design') == random_projection_design.DESIGN
            if not pending_pointer:
                raise RuntimeError('This run already has a release; inspect it before submitting')
        receipt = run / 'provenance/submission.json'
        previous = read(receipt) if receipt.exists() else {'launch_identity': identity, 'attempts': []}
        if previous['launch_identity'] != identity:
            raise RuntimeError('Prior submission belongs to a different run snapshot')
        attempts = previous['attempts']
        ensure_prior_jobs_terminal(run, attempts)
        jobs, settings = inputs(run / 'config')
        graph = stages(jobs, settings, missing_outputs(run, jobs) if args.resume else None,
                       missing_corrections(run, settings) if args.resume else None)
        attempt = {'status': 'submitting', 'jobs': {}, 'commands': []}
        record = {'launch_identity': identity, 'attempts': [*attempts, attempt]}
        for stage in graph:
            cmd = command(run, stage, attempt['jobs'], settings)
            attempt['commands'].append({'stage': stage.name, 'command': cmd})
            atomic_json(receipt, record)
            print(shlex.join(cmd), flush=True)
            job_id = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            if not re.fullmatch(r'[1-9][0-9]*', job_id):
                raise RuntimeError(f'Invalid Slurm job ID: {job_id}')
            attempt['jobs'][stage.name] = job_id
            atomic_json(receipt, record)
        attempt['status'] = 'submitted'
        atomic_json(receipt, record)
        print(json.dumps(attempt['jobs'], sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('export-schedules', help='Print the public Slurm schedules from the complete job design')
    status = sub.add_parser('status', help='Summarize canonical release or fresh-run outputs')
    status.add_argument('--run-id')
    verify = sub.add_parser('verify', help='Verify the relocated canonical release')
    verify.add_argument('--full', action='store_true', help='Also hash large binary artifacts')
    verify.add_argument('--current', action='store_true', help='Verify the paper release (default)')
    verify.add_argument('--data-root', type=Path, help='Use a hydrated survival_complete directory with the public receipt')
    export = sub.add_parser('export-receipt', help='Print the paper receipt from the hydrated seven study views')
    export.add_argument('--data-root', type=Path, default=ROOT)
    launch = sub.add_parser('train', help='Preview or submit one sealed reproduction')
    launch.add_argument('--run-id', required=True)
    launch.add_argument('--design', choices=('benchmark', transfer_design.DESIGN, skcm_design.DESIGN,
                                             coxnet_design.DESIGN, random_projection_design.DESIGN),
                        help='Select a survival benchmark design')
    mode = launch.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Preview without writing or submitting (default)')
    mode.add_argument('--submit', action='store_true', help='Submit a previously approved reproduction')
    launch.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.command == 'export-schedules':
        print(json.dumps(public_schedules(), sort_keys=True, indent=2))
        return
    if args.command == 'export-receipt':
        import current_results

        result = current_results.build_receipt(args.data_root.resolve())
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.command == 'train':
        train(args)
        return
    if args.command == 'status' and args.run_id is not None:
        run = run_directory(args.run_id)
        check_seal(run)
        jobs, settings = inputs(run / 'config')
        missing = set(missing_outputs(run, jobs))
        counts = Counter(j.get('view', j['task']) for i, j in enumerate(jobs) if i not in missing)
        result = {'run_id': run.name, 'design': settings.get('design', 'benchmark'),
                  'jobs_complete': len(jobs) - len(missing), 'jobs_expected': len(jobs),
                  'complete_by_task': counts, 'release_present': (run / 'provenance/release.json').is_file()}
        if settings.get('design') == coxnet_design.DESIGN:
            active = coxnet_publication.active(ROOT)
            result['active_result'] = active['index'] if active and active['run'] == f'runs/{run.name}' else None
        if settings.get('design') == random_projection_design.DESIGN:
            active = random_projection_publication.active(ROOT)
            result['cpu_gate_passed'] = (run / 'provenance/projection_cpu_gate.json').is_file()
            result['active_result'] = active['index'] if active and active['run'] == f'runs/{run.name}' else None
        pending = missing_corrections(run, settings)
        if pending is not None:
            result['combat_expected'] = len(transfer_design.combat_slots())
            result['combat_complete'] = result['combat_expected'] - len(pending)
        print(json.dumps(result, indent=2))
        return
    import current_results

    pointer = current_results.inspect(ROOT)
    if pointer is None:
        parser.error('The current survival release receipt is missing')
    if args.command == 'status':
        result = {'status': pointer['status'], 'schema': pointer['schema'], **pointer['counts'],
                  'metrics': 'reports/metrics.csv'}
    else:
        data_root = args.data_root.resolve() if args.data_root else ROOT
        if data_root.name != ROOT.name:
            parser.error('The data directory must be named survival_complete inside the hydrated package')
        result = current_results.verify_current(data_root, pointer, full=args.full)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
