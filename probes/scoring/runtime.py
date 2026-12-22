"""Model loading and precision controls shared by the fresh workers."""

import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .contract import CANONICAL, checked, input_path, read_json


@contextmanager
def historical_runtime(plan, output):
    # Historical loaders use package-relative paths. Stage just their checked code.
    prefixes = ("fdx_axis_study", "fdx_attention_study", "fdx_pretraining_study", "fdx_probes", "m1000")
    loaded = set(sys.modules)
    if any(name.split(".", 1)[0] in prefixes for name in loaded):
        raise RuntimeError("Run the scorer in a fresh Python process to isolate historical model packages")
    original_path = list(sys.path)
    original_bytecode = sys.dont_write_bytecode
    with TemporaryDirectory(prefix=".probe-code-", dir=output) as temp:
        root = Path(temp)
        for logical, record in plan["historical_code"].items():
            path = root / logical
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(input_path(record), path)
            checked(path, record["sha256"])
        sys.path[:0] = [str(root), str(CANONICAL)]
        sys.dont_write_bytecode = True
        try:
            yield
        finally:
            sys.path[:] = original_path
            sys.dont_write_bytecode = original_bytecode
            for name in set(sys.modules) - loaded:
                if name.split(".", 1)[0] in prefixes:
                    del sys.modules[name]


def configure_device(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
    import torch

    if device == "cuda":
        count = torch.cuda.device_count()
        print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')} torch_device_count={count}", flush=True)
        if count != 1:
            raise RuntimeError(f"Each worker needs one visible CUDA device, found {count}")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    return torch.device(device)


def load_adapter(plan, checkpoint, device):
    from fdx_axis_study.extended_probes.models import Adapter, construct

    input_path(checkpoint["checkpoint_receipt"])
    if plan["study"] == "comparisons":
        # The original constructor authenticates the checkpoint, checks its seed and
        # step, and strictly loads the full training state, including native heads.
        from .contract import WORKSPACE, workspace_path

        record = dict(checkpoint["native"], checkpoint=str(workspace_path(WORKSPACE / checkpoint["checkpoint"]["path"])),
                      checkpoint_sha256=checkpoint["checkpoint"]["sha256"])
        return construct(record, device)

    import torch
    from m1000.model import AxisSSL, setup

    path = input_path(checkpoint["checkpoint"])
    config = read_json(input_path(plan["sources"]["canonical_config"]))
    saved = torch.load(path, map_location="cpu", weights_only=False)
    expected = dict(step=checkpoint["step"], seed=config["seed"], model_config=config["model_config"],
                    arm_config=config["arm_config"], loss_config=config["loss"])
    mismatches = [key for key, value in expected.items() if saved.get(key) != value]
    if mismatches:
        raise ValueError(f"Checkpoint identity differs at {path}: {', '.join(mismatches)}")
    setup(config["seed"])
    model = AxisSSL(config["model_config"], config["arm_config"], config["loss"], False)
    model.load_state_dict(saved["training_state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    adapter = Adapter(model, dict(expected, arm="M1000"), None)
    if (adapter.loss, adapter.alignment) != (config["arm_config"]["loss"], config["arm_config"]["alignment"]):
        raise ValueError(f"Native matching adapter differs from the canonical config at {path}")
    return adapter
