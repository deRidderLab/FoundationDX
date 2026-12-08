"""Extract the frozen M1000 representations once per locked TCGA patient."""

from __future__ import annotations

import argparse
import importlib.util
import sys

import numpy as np

from common import file_sha256, write_json
from protocol import (
    BUNDLE,
    N_GENES,
    OUTPUTS,
    RECEIPT,
    WIDTH,
    atomic_directory,
    committed,
    config,
    exclusive,
    panel_and_folds,
    read_json,
    require_gpu,
    run_identity,
    save_receipt,
    signature,
)


def prepared_identity(cancer: str, ids: list[str], run: str) -> dict:
    return {"run": run, "cancer": cancer, "patient_ids_sha256": signature(ids)}


def cache_identity(cancer: str, ids: list[str], run: str) -> dict:
    return {
        **prepared_identity(cancer, ids, run),
        "tpm_receipt_sha256": file_sha256(OUTPUTS / "prepared" / cancer / RECEIPT),
    }


def cache_directory(cancer: str):
    return OUTPUTS / "representations" / cancer


def package_api():
    spec = importlib.util.spec_from_file_location("mutation_m1000_export", BUNDLE / "downstream.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load the local M1000 export under {BUNDLE}")
    api = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(BUNDLE))
    try:
        spec.loader.exec_module(api)
    finally:
        sys.path.pop(0)
    return api


def extract(index: int) -> None:
    cfg = config()
    run = run_identity()["signature"]
    panel, folds = panel_and_folds()
    cancers = sorted(panel.cancer.unique())
    if not 0 <= index < len(cancers):
        raise ValueError(f"Invalid cancer array index {index}")
    cancer = cancers[index]
    ids = sorted(folds.loc[folds.cancer.eq(cancer), "patient_id"].unique())
    inputs = OUTPUTS / "prepared" / cancer
    destination = cache_directory(cancer)
    with exclusive(f"embed_{cancer}"):
        if committed(inputs, prepared_identity(cancer, ids, run)) is None:
            raise FileNotFoundError(inputs)
        expected = cache_identity(cancer, ids, run)
        if committed(destination, expected) is not None:
            print(f"[VALIDATED] {cancer} frozen representations for {len(ids)} patients", flush=True)
            return
        if read_json(inputs / "patients.json") != ids:
            raise ValueError(f"Prepared ID order differs from the folds for {cancer}")

        torch = require_gpu(cfg)
        api = package_api()
        values = np.load(inputs / "tpm.npy", allow_pickle=False)
        if values.shape != (len(ids), N_GENES) or values.dtype != np.float32:
            raise ValueError(f"Invalid prepared TPM array for {cancer}")
        standardized = api.normalize_expression(values, input_scale="tpm")
        model = api.load_model(device="cuda")
        batch_size = int(cfg["runtime"]["m1000_extraction_batch_size"])
        with atomic_directory(destination) as temporary:
            shape = (len(ids), N_GENES, WIDTH)
            tokens = np.lib.format.open_memmap(temporary / "tokens.npy", mode="w+", dtype=np.float16, shape=shape)
            pma = np.empty((len(ids), WIDTH), dtype=np.float32)
            mean = np.empty_like(pma)
            maximum = np.empty_like(pma)
            for batch in api.iter_embeddings(model, standardized, batch_size=batch_size, return_tokens=True):
                location = slice(batch["start"], batch["end"])
                quantized = batch["tokens"].astype(np.float16)
                if not np.isfinite(quantized).all():
                    raise ValueError(f"Nonfinite token value after FP16 conversion in {cancer}")
                tokens[location] = quantized
                restored = quantized.astype(np.float32)
                pma[location] = batch["pooled"]
                mean[location] = restored.mean(axis=1)
                maximum[location] = restored.max(axis=1)
            tokens.flush()
            del tokens
            for name, values in (("pma_native", pma), ("mean", mean), ("max", maximum)):
                np.save(temporary / f"{name}.npy", values, allow_pickle=False)
            write_json(temporary / "patients.json", ids)
            save_receipt(
                temporary,
                expected,
                shape=list(shape),
                token_dtype="float16",
                inference_dtype="float32",
                device=torch.cuda.get_device_name(0),
            )
        print(f"[COMPLETE] {cancer} frozen representations for {len(ids)} patients", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    extract(parser.parse_args().index)


if __name__ == "__main__":
    main()
