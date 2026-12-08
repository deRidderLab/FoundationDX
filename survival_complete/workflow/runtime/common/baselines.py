"""Native-coordinate pooled baselines in isolated checkpoint environments."""
from pathlib import Path
import hashlib
import subprocess
import numpy as np
from .core import ROOT, config, digest, complete, is_complete, atomic_json, read_json, sha256


class BaselineEncoder:
    def __init__(self, family, gene_order):
        if family not in {'penalized_cox', 'bulkrnabert', 'bulkformer'}:
            raise ValueError('Unknown baseline family')
        self.family, self.genes = family, list(gene_order)
        registry = read_json(ROOT / 'provenance/encoders.json')
        self.source_hash = registry['baseline_identity'][family]

    def extract(self, values, ids, directory, context):
        directory = Path(directory)
        identity = digest({'family': self.family, 'model': self.source_hash,
            'input': hashlib.sha256(np.asarray(values, np.float32).tobytes()).hexdigest(),
            'genes': self.genes, 'ids': list(ids), 'context': context})
        if is_complete(directory, identity):
            return {'features': np.load(directory / 'features.npy', mmap_mode='r')}
        directory.mkdir(parents=True, exist_ok=True)
        if self.family == 'penalized_cox':
            np.save(directory / 'features.npy', np.asarray(values, np.float32))
            atomic_json(directory / 'model_audit.json', {'family': self.family,
                'input_coordinate': 'natural_log_source_expression', 'imputation': 'deferred_to_training_partition',
                'model_input_genes': len(self.genes)})
        else:
            np.save(directory / 'source.npy', np.asarray(values, np.float32))
            atomic_json(directory / 'source_genes.json', self.genes)
            executable = config()['jax_python' if self.family == 'bulkrnabert' else 'bulkformer_python']
            command = [executable, '-B', str(ROOT / 'scripts/extract_baseline.py'),
                '--family', self.family, '--source', str(directory / 'source.npy'),
                '--genes', str(directory / 'source_genes.json'), '--output', str(directory)]
            with (directory / 'extract.out').open('w') as out, (directory / 'extract.err').open('w') as err:
                subprocess.run(command, check=True, stdout=out, stderr=err)
            (directory / 'source.npy').unlink()
        result = np.load(directory / 'features.npy', mmap_mode='r')
        if len(result) != len(ids) or (self.family != 'penalized_cox' and not np.isfinite(result).all()):
            raise ValueError('Invalid pooled baseline features')
        atomic_json(directory / 'audit.json', {'family': self.family, 'ids': list(ids),
            'identity': identity, 'source_coordinate': 'natural_log_before_native_model_bridge',
            'source_gene_count': len(self.genes), 'context': context})
        complete(directory, identity, [directory / n for n in ('features.npy', 'audit.json', 'model_audit.json')])
        return {'features': result}
