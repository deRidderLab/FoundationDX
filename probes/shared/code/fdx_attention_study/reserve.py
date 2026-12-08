"""Freeze previously unprobed validation samples before any new model scores."""
import numpy as np

from .common import CACHE, REPO, ROOT, atomic_json, checked, config, read_json, sha256


def select_samples(split, previous, count, seed):
    training = split["train_sample_ids"]
    validation = split["val_sample_ids"]
    if len(set(training)) != len(training) or len(set(validation)) != len(validation):
        raise ValueError("Sample IDs are not unique")
    if set(training) & set(validation):
        raise ValueError("Pretraining train and validation sample IDs overlap")
    if not set(previous["validation_ids"]) <= set(validation):
        raise ValueError("Historical probe validation IDs are outside the pretraining split")
    used = set(previous["validation_ids"]) | set(previous["training_baseline_ids"])
    eligible = [index for index, name in enumerate(validation) if name not in used]
    if count < 1 or len(eligible) < count:
        raise ValueError("Insufficient previously unprobed validation samples")
    chosen = sorted(np.random.default_rng(seed).choice(eligible, count, replace=False).tolist())
    return {"validation_cache_indices": chosen, "sample_ids": [validation[i] for i in chosen],
            "eligible_count": len(eligible), "previous_probe_validation_count": len(previous["validation_ids"])}


def freeze_samples():
    split_path = CACHE / "train_val_split.json"
    previous_path = REPO / "fdx_thermometers/prepared/reference_samples.json"
    data = read_json(CACHE / "data.json")
    checked(split_path, data["files"]["train_val_split.json"])
    cfg = config()["confirmation"]
    selection = select_samples(read_json(split_path), read_json(previous_path), cfg["sample_count"], cfg["selection_seed"])
    result = selection | {"selection_seed": cfg["selection_seed"], "count": cfg["sample_count"],
                          "scope": cfg["scope"], "checkpoint_rule": cfg["checkpoint_rule"],
                          "gene_properties": "Existing gene panels remain development evidence; this reservation confirms sample prediction only.",
                          "source_sha256": {str(path): sha256(path) for path in (split_path, previous_path)}}
    destination = ROOT / "confirmation_samples.json"
    if destination.exists():
        if read_json(destination) != result:
            raise ValueError("Existing confirmation selection differs")
    else:
        atomic_json(destination, result)
    return result
