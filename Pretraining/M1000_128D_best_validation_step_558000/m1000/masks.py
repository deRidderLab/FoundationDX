"""Unchanged random view samplers from the trained source."""
import numpy as np


class Masks:
    def __init__(self, gene_count, arm, seed):
        self.gene_count = gene_count
        self.arm = arm
        if arm["context_genes"] + arm["target_genes"] > gene_count and arm["disjoint"]:
            raise ValueError("Disjoint panels exceed total genes")
        self.context_rng = np.random.default_rng(seed)
        self.target_rng = np.random.default_rng(seed + 100000)
        self.context_counts = np.zeros(gene_count, dtype=np.int64)
        self.target_counts = np.zeros(gene_count, dtype=np.int64)
        self.samples = 0
        self.overlap = 0

    def sample(self, batch_size, count=True):
        a, b = self.arm["context_genes"], self.arm["target_genes"]
        context, target = [], []
        for _ in range(batch_size):
            permutation = self.context_rng.permutation(self.gene_count)
            ca = np.sort(permutation[:a])
            cb = np.sort(permutation[a:a + b] if self.arm["disjoint"] else self.target_rng.choice(self.gene_count, b, replace=False))
            context.append(ca)
            target.append(cb)
            if count:
                self.context_counts[ca] += 1
                self.target_counts[cb] += 1
                self.samples += 1
                self.overlap += len(np.intersect1d(ca, cb, assume_unique=True))
        return np.stack(context), np.stack(target)

    def state_dict(self):
        return {"context_rng": self.context_rng.bit_generator.state, "target_rng": self.target_rng.bit_generator.state,
                "context_counts": self.context_counts.copy(), "target_counts": self.target_counts.copy(),
                "samples": self.samples, "overlap": self.overlap}

    def load_state_dict(self, state):
        self.context_rng.bit_generator.state = state["context_rng"]
        self.target_rng.bit_generator.state = state["target_rng"]
        self.context_counts = state["context_counts"].copy()
        self.target_counts = state["target_counts"].copy()
        self.samples, self.overlap = state["samples"], state["overlap"]

    def summary(self):
        return {"samples": self.samples, "mean_context_target_overlap": self.overlap / max(self.samples, 1),
                "context_genes": self.arm["context_genes"], "target_genes": self.arm["target_genes"],
                "context_min_count": int(self.context_counts.min()), "target_min_count": int(self.target_counts.min()),
                "context_max_count": int(self.context_counts.max()), "target_max_count": int(self.target_counts.max()),
                "disjoint": self.arm["disjoint"], "coverage_warmup": False, "target_views": 1}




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

