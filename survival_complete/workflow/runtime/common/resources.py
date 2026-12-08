"""GPU resource classes with one shared concurrency budget across arrays."""
from .core import ROOT, config, read_json, code_identity


def gpu_profiles(settings=None):
    settings = config() if settings is None else settings
    profiles = settings['gpu_profiles']
    if set(profiles) != {'small', 'large'}:
        raise ValueError('Expected the independently gated small and large GPU profiles')
    maximum = settings['max_concurrent_gpu_jobs']
    if type(maximum) is not int or maximum < 1:
        raise ValueError('The global GPU concurrency limit must be a positive integer')
    families = []
    limits = []
    for name, profile in profiles.items():
        limit = profile['max_concurrent_jobs']
        if type(limit) is not int or limit < 1:
            raise ValueError(f'{name}: concurrency must be a positive integer')
        expected_gres = 'gpu:2g.20gb:1' if name == 'small' else 'gpu:7g.79gb:1'
        if profile['gres'] != expected_gres:
            raise ValueError(f'{name}: the smoke gate is bound to {expected_gres}')
        if not profile['families']:
            raise ValueError(f'{name}: no model families assigned')
        families.extend(profile['families'])
        limits.append(limit)
    if sum(limits) > maximum:
        raise ValueError('Per-profile GPU limits exceed the shared concurrency budget')
    if len(families) != len(set(families)) or set(families) != {'m1000', 'bulkformer', 'bulkrnabert'}:
        raise ValueError('Every model family must belong to exactly one GPU profile')
    if profiles['large']['families'] != ['bulkrnabert']:
        raise ValueError('Dense-attention BulkRNABERT must use its larger-profile gate')
    return profiles


def profile_for_job(job, settings=None):
    for name, profile in gpu_profiles(settings).items():
        if job['family'] in profile['families']:
            return name
    raise ValueError(f'Unassigned GPU model family: {job["family"]}')


def partition_jobs(jobs, settings=None):
    result = {name: [] for name in gpu_profiles(settings)}
    for index, job in enumerate(jobs):
        if job['family'] == 'penalized_cox':
            continue
        result[profile_for_job(job, settings)].append(index)
    return result


def array_spec(indices, concurrency):
    """Compress sparse original job indices without changing their identities."""
    indices = sorted(indices)
    if not indices or len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError('Array indices must be nonempty, unique nonnegative integers')
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError('Array concurrency must be a positive integer')
    ranges = []
    start = end = indices[0]
    for index in indices[1:]:
        if index == end + 1:
            end = index
        else:
            ranges.append(str(start) if start == end else f'{start}-{end}')
            start = end = index
    ranges.append(str(start) if start == end else f'{start}-{end}')
    return ','.join(ranges) + f'%{concurrency}'


def smoke_marker(profile):
    if profile not in gpu_profiles():
        raise ValueError(f'Unknown GPU profile: {profile}')
    return ROOT / 'provenance' / f'gpu_smoke_{profile}.json'


def smoke_passed(profile):
    marker = smoke_marker(profile)
    if not marker.is_file():
        return False
    result = read_json(marker)
    return (result.get('status') == 'complete' and result.get('profile') == profile
            and result.get('code_identity') == code_identity()
            and result.get('requested_gres') == gpu_profiles()[profile]['gres'])
