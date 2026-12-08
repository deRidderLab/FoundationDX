"""Unchanged recoverable batch ordering; incomplete batches are dropped."""
import numpy as np


class BatchOrder:
    def __init__(self, count, batch_size, seed):
        if count < batch_size:
            raise ValueError("Not enough training samples")
        self.count, self.batch_size = count, batch_size
        self.rng = np.random.default_rng(seed)
        self.permutation = self.rng.permutation(count)
        self.offset = 0
        self.completed_passes = 0

    def next(self):
        if self.offset + self.batch_size > self.count:
            self.permutation = self.rng.permutation(self.count)
            self.offset = 0
            self.completed_passes += 1
        index = self.permutation[self.offset:self.offset + self.batch_size]
        self.offset += self.batch_size
        return index

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "permutation": self.permutation.copy(), "offset": self.offset,
                "completed_passes": self.completed_passes, "count": self.count, "batch_size": self.batch_size}

    def load_state_dict(self, saved):
        if saved["count"] != self.count or saved["batch_size"] != self.batch_size:
            raise ValueError("Sample-order dimensions changed")
        if not np.array_equal(np.sort(saved["permutation"]), np.arange(self.count)):
            raise ValueError("Invalid saved sample permutation")
        if not 0 <= saved["offset"] <= self.count:
            raise ValueError("Invalid saved sample offset")
        self.rng.bit_generator.state = saved["rng"]
        self.permutation = saved["permutation"].copy()
        self.offset = saved["offset"]
        self.completed_passes = saved["completed_passes"]

