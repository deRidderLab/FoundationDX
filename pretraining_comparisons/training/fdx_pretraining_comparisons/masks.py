"""Recoverable first-target-compatible random masks with independent extra targets."""
import numpy as np
from fdx_pretraining_study.masks import Masks


class MultiMasks:
    def __init__(self, genes, arm, seed):
        self.genes, self.arm = genes, dict(arm)
        self.base = Masks(genes, arm, seed)
        self.extra = [np.random.default_rng(seed + 100000 + i) for i in range(1, arm['target_views'])]
        self.extra_overlap = np.zeros(len(self.extra), dtype=np.int64)
        self.all_genes = np.arange(genes)

    def sample(self, batch_size, count=True):
        c, t = self.base.sample(batch_size, count=count)
        targets = [t]
        for i, rng in enumerate(self.extra):
            part = []
            for context in c:
                choices = (np.setdiff1d(self.all_genes, context, assume_unique=True)
                           if self.arm['disjoint'] else self.all_genes)
                selected = np.sort(rng.choice(choices, self.arm['target_genes'], replace=False))
                if count:
                    self.extra_overlap[i] += len(np.intersect1d(context, selected, assume_unique=True))
                part.append(selected)
            targets.append(np.stack(part))
        return c, np.stack(targets, axis=1)

    def state_dict(self):
        return {'base': self.base.state_dict(), 'extra': [r.bit_generator.state for r in self.extra],
                'extra_overlap': self.extra_overlap.copy(), 'views': self.arm['target_views']}

    def load_state_dict(self, state):
        if state['views'] != self.arm['target_views']:
            raise ValueError('Recovery view count changed')
        self.base.load_state_dict(state['base'])
        for rng, saved in zip(self.extra, state['extra']):
            rng.bit_generator.state = saved
        self.extra_overlap = state['extra_overlap'].copy()

    def summary(self):
        result = self.base.summary()
        result.update(target_views=self.arm['target_views'], target_target_overlap_allowed=True,
                      extra_context_target_overlap=(self.extra_overlap / max(self.base.samples, 1)).tolist())
        return result
