"""Authenticate units produced by this run; historical results are explicit inputs."""
from . import core


def verify_source(job):
    expected = next((j for j in core.read_json(core.ROOT / 'config/jobs.json')
                     if j['job_id'] == job['job_id']), None)
    if expected != job:
        raise RuntimeError('Job differs from the sealed local schedule')
    core.authenticate_job_inputs(job)
    out = core.output_directory(job)
    if not core.is_complete(out, core.job_identity(job)):
        raise RuntimeError('Missing required local unit: ' + job['job_id'])
    return core, out


def origin_receipt(job, source, out):
    if source is not core or not out.is_relative_to(core.ROOT):
        raise RuntimeError('Cross-run unit routing is prohibited')
    corrected = job['task'] == 'soft_tissue_sarcoma' and job['family'] == 'm1000'
    return {'source_run': core.ROOT.name, 'source_code_identity': core.code_identity(),
            'source_job_id': job['job_id'], 'source_job_identity': core.job_identity(job),
            'source_completion_sha256': core.sha256(out / 'complete.json'),
            'input_correction': 'TCGA_SARC_canonical_v2' if corrected else
                                'glmnet_time_safe_warm_refit' if job['family'] == 'penalized_cox' else 'unchanged'}
