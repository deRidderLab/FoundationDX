"""One verified cache; all arms use the same native ARCHS4 sample order."""
import os
import shutil
import time

import numpy as np

from fdx_probes.common import atomic_json, checked, digest, locked, read_json, sha256
from .common import ROOT, SOURCE, core, protocol, storage_guard


def prepare_data():
    manifest = protocol()
    folder = ROOT / "prepared"
    folder.mkdir(exist_ok=True)
    with locked(folder / "cache.lock"):
        receipt_path = folder / "data.json"
        if receipt_path.exists():
            saved = read_json(receipt_path)
            if saved["protocol"] != digest(manifest):
                raise ValueError("Data cache protocol changed")
            for name, checksum in saved["files"].items():
                checked(folder / name, checksum)
            return saved
        storage_guard()
        source = read_json(SOURCE / "config/experiment.json")
        for path, expected in ((source["dataset"]["expression_path"], source["expected_dataset_sha256"]),
                               (source["dataset"]["expression_column_mapping"]["gene_symbol_map"], source["expected_mapping_sha256"])):
            checked(path, expected)
        genes = (SOURCE / "metadata/gene_names.txt").read_text().splitlines()
        reader = core()
        x, ids, preprocessing = reader.read_expression_dataset(source["dataset"], genes)
        train, val, split = reader.load_verified_split(SOURCE / "metadata/train_val_split.json", ids)
        xt, xv, stats = reader.standardize_train_val(x, train, val)
        expected = read_json(SOURCE / "metadata/preprocessing.json")["standardization"]
        for key in ("mean", "std"):
            if not np.array_equal(stats[key], expected[key]):
                raise ValueError("Standardization differs from the verified reference")
        files = []
        for name, values in (("train.npy", xt), ("val.npy", xv)):
            with (folder / (name + ".tmp")).open("wb") as handle:
                np.save(handle, values, allow_pickle=False)
            os.replace(folder / (name + ".tmp"), folder / name)
            files.append(name)
        for name in ("gene_names.txt", "preprocessing.json", "train_val_split.json"):
            shutil.copyfile(SOURCE / "metadata" / name, folder / name)
            checked(folder / name, sha256(SOURCE / "metadata" / name))
            files.append(name)
        saved = {"protocol": digest(manifest), "dataset": source["dataset"],
                 "dataset_sha256": source["expected_dataset_sha256"], "mapping_sha256": source["expected_mapping_sha256"],
                 "preprocessing": preprocessing, "split": split, "normalization_exact": True,
                 "train_shape": list(xt.shape), "validation_shape": list(xv.shape), "created_at": time.time(),
                 "files": {name: sha256(folder / name) for name in files}}
        atomic_json(receipt_path, saved)
        storage_guard()
        return saved


def load_data():
    prepare_data()
    return tuple(np.load(ROOT / "prepared" / name, mmap_mode="r", allow_pickle=False) for name in ("train.npy", "val.npy"))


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
