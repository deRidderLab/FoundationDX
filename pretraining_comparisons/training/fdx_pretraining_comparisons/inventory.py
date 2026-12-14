"""Exactly matched source selection; checkpoint existence is separate from probe completion."""
from pathlib import Path
import time
from .common import ROOT, REPO, config, atomic_json, read_json, checked, probe_method_signature, training_signature


def original_records():
    return read_json(REPO / 'fdx_tcga_probes/registry.json')['records']


def source_record(arm, step):
    cfg = config(); recipe = cfg['arms'][arm]
    run = ROOT / 'runs' / arm
    own = run / 'checkpoints' / f'step_{step:06d}'
    replacement = (run / 'replacement.json').exists()
    verified = (run / 'replay_verified.json').exists()
    if (own / 'ready.json').exists() and (not recipe.get('legacy') or replacement or (verified and step == 1800)):
        ready = read_json(own / 'ready.json')
        if ready['training_signature'] != training_signature(arm):
            raise ValueError(f'{arm}/{step} was trained with a different registered implementation')
        return {'name': f'{arm}_s0_step{step:06d}', 'arm': arm, 'step': step,
                'checkpoint': str(own / 'checkpoint.pt'), 'checkpoint_sha256': ready['files']['checkpoint.pt'],
                'kind': 'replacement' if replacement else 'verified_replay' if recipe.get('legacy') else 'new',
                'training_signature': ready['training_signature']}
    if replacement or not recipe.get('legacy') or step == 1800:
        return None
    stages = (['attention_screen', 'attention_replication'] if arm == 'R'
              else ['pretraining_screen', 'pretraining_focused'])
    stage = stages[0] if step <= 7200 else stages[1]
    hits = [r for r in original_records() if r['stage'] == stage and r['arm'] == recipe['legacy']
            and r['seed'] == 0 and r['age_unit'] == 'step' and r['age'] == step]
    if len(hits) != 1:
        raise ValueError(f'Expected exactly one matching source for {arm}/{step}; got {len(hits)}')
    r = hits[0]
    return {'name': r['name'], 'arm': arm, 'step': step, 'checkpoint': r['checkpoint'],
            'checkpoint_sha256': r['checkpoint_sha256'], 'kind': 'archived', 'source_protocol': r['source_protocol']}


def require_source(arm, step, verify=True):
    if arm not in config()['arms'] or step not in config()['checkpoint_steps']:
        raise ValueError('Arm/age not registered')
    record = source_record(arm, step)
    if record is None:
        raise FileNotFoundError(f'No approved checkpoint at {arm}/{step}')
    if verify:
        checked(record['checkpoint'], record['checkpoint_sha256'])
    return record


def inventory():
    cfg = config(); rows = []
    method = probe_method_signature()
    panel_path = ROOT / 'prepared/receipt.json'
    panel_sig = read_json(panel_path)['signature'] if panel_path.exists() else None
    for arm, recipe in cfg['arms'].items():
        for step in cfg['checkpoint_steps']:
            record = source_record(arm, step)
            done = ROOT / 'results' / arm / f'step_{step:06d}' / 'done.json'
            tested = False
            if done.exists() and record:
                prior = read_json(done)
                tested = (prior['source']['checkpoint_sha256'] == record['checkpoint_sha256']
                          and prior.get('panel_signature') == panel_sig and prior.get('method_signature') == method
                          and (Path(prior['cache']) / 'done.json').is_file())
            rows.append({'arm': arm, 'step': step, 'recipe': recipe, 'source': record,
                         'available': bool(record and Path(record['checkpoint']).is_file()),
                         'tested': tested, 'result': str(done) if tested else None})
    value = {'schema': 'fdx_axis_inventory_v1', 'updated_at': time.time(), 'rows': rows,
             'required': len(rows), 'available': sum(r['available'] for r in rows),
             'tested': sum(r['tested'] for r in rows)}
    atomic_json(ROOT / 'inventory.json', value)
    path = ROOT / 'docs/model_axis_inventory.md'
    content = path.read_text().split('\n## Live implementation progress')[0]
    content += '\n## Live implementation progress\n\n'
    content += '| Arm | Available updates | Missing updates | Both probes completed |\n|---|---|---|---|\n'
    for arm in cfg['arms']:
        parts = [r for r in rows if r['arm'] == arm]
        content += f"| {arm} | {', '.join(str(r['step']) for r in parts if r['available']) or 'none'} | {', '.join(str(r['step']) for r in parts if not r['available']) or 'none'} | {', '.join(str(r['step']) for r in parts if r['tested']) or 'none'} |\n"
    path.write_text(content)
    return value
