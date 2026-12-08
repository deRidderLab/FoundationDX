#!/usr/bin/env python
"""Generate BulkRNABert embeddings for available TCGA cancer TPM matrices."""

from __future__ import annotations

import argparse
import gc
import re
import sys
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_ROOT = SCRIPT_DIR / "ourRun"
DEFAULT_COMMON_GENE_LIST = SCRIPT_DIR / "data" / "bulkrnabert" / "common_gene_id.txt"
DEFAULT_CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints"

TPM_RE = re.compile(r"^tpm_tumor_new_(?P<cancer>[A-Za-z0-9]+)_transposed\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run BulkRNABert layer-4 mean embeddings for all canonical TCGA TPM "
            "matrices found under raw/tcga_*."
        )
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--common-gene-list", type=Path, default=DEFAULT_COMMON_GENE_LIST)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--model-name", default="bulk_rna_bert_tcga")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--cancers",
        nargs="+",
        default=None,
        help="Optional cancer codes to run, e.g. BRCA LUAD. Defaults to all discovered canonical TCGA cancer types.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs even when requested output files already exist.",
    )
    parser.add_argument(
        "--save-npy",
        action="store_true",
        help="Also save <CANCER>_bulkrnabert_embeddings.npy and sample id text files.",
    )
    return parser.parse_args()


def strip_ensg_version(value: str) -> str:
    value = str(value).strip()
    if value.startswith("ENSG") and "." in value:
        return value.split(".", 1)[0]
    return value


def discover_tcga_tpm_files(raw_root: Path) -> tuple[dict[str, Path], list[Path]]:
    """Return canonical cancer-code TPM files and noncanonical TPM files."""
    tpm_files: dict[str, Path] = {}
    skipped: list[Path] = []

    for path in sorted(raw_root.glob("tcga_*/tpm_tumor_new_*_transposed.csv")):
        match = TPM_RE.match(path.name)
        if match is None:
            skipped.append(path)
            continue

        cancer_from_dir = path.parent.name.removeprefix("tcga_").upper()
        cancer_from_file = match.group("cancer").upper()

        if cancer_from_dir != cancer_from_file:
            skipped.append(path)
            continue

        tpm_files[cancer_from_file] = path

    return tpm_files, skipped


def explicit_tpm_files(raw_root: Path, cancers: list[str]) -> dict[str, Path]:
    tpm_files: dict[str, Path] = {}
    missing: list[Path] = []

    for cancer in cancers:
        cancer = cancer.upper()
        path = raw_root / f"tcga_{cancer.lower()}" / f"tpm_tumor_new_{cancer}_transposed.csv"
        if path.exists():
            tpm_files[cancer] = path
        else:
            missing.append(path)

    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing requested TPM file(s):\n{missing_text}")

    return tpm_files


def outputs_complete(out_csv: Path, out_npy: Path, out_ids: Path, save_npy: bool) -> bool:
    paths = [out_csv]
    if save_npy:
        paths.extend([out_npy, out_ids])
    return all(path.exists() and path.stat().st_size > 0 for path in paths)


def load_gene_order(common_gene_list: Path) -> list[str]:
    with common_gene_list.open("r") as handle:
        return [strip_ensg_version(line) for line in handle if line.strip()]


def load_model(checkpoint_dir: Path, model_name: str):
    sys.path.insert(0, str(SCRIPT_DIR))

    from multiomics_open_research.bulk_rna_bert.pretrained import (  # noqa: PLC0415
        get_bulkrnabert_pretrained_model,
    )

    parameters, forward_fn, tokenizer, config = get_bulkrnabert_pretrained_model(
        model_name=model_name,
        embeddings_layers_to_save=(4,),
        checkpoint_directory=str(checkpoint_dir),
    )
    return parameters, hk.transform(forward_fn), tokenizer, config


def write_embeddings_for_cancer(
    *,
    cancer: str,
    tpm_path: Path,
    out_root: Path,
    gene_order: list[str],
    parameters,
    forward_fn,
    tokenizer,
    config,
    rng,
    batch_size: int,
    overwrite: bool,
    save_npy: bool,
) -> None:
    out_dir = out_root / cancer
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{cancer}_bulkrnabert_embeddings.csv"
    out_npy = out_dir / f"{cancer}_bulkrnabert_embeddings.npy"
    out_ids = out_dir / f"{cancer}_bulkrnabert_sample_ids.txt"

    if not overwrite and outputs_complete(out_csv, out_npy, out_ids, save_npy):
        print(f"[{cancer}] Skipping existing output(s): {out_dir}", flush=True)
        return

    tmp_csv = out_csv.with_suffix(out_csv.suffix + ".tmp")
    if tmp_csv.exists():
        tmp_csv.unlink()

    print("\n" + "=" * 80, flush=True)
    print(f"[{cancer}] TPM: {tpm_path}", flush=True)
    print(f"[{cancer}] CSV: {out_csv}", flush=True)
    if save_npy:
        print(f"[{cancer}] NPY: {out_npy}", flush=True)
        print(f"[{cancer}] IDS: {out_ids}", flush=True)
    print("=" * 80, flush=True)

    data = pd.read_csv(tpm_path, index_col=0)
    data.index = data.index.astype(str)
    data.columns = [strip_ensg_version(column) for column in data.columns]
    data = data.loc[:, ~pd.Index(data.columns).duplicated(keep="first")]
    print(f"[{cancer}] Raw TPM matrix: {data.shape} (samples x genes)", flush=True)

    expr = data.reindex(columns=gene_order, fill_value=0.0)
    print(f"[{cancer}] Aligned TPM matrix: {expr.shape} (samples x common_genes)", flush=True)

    if hasattr(config, "n_genes") and expr.shape[1] != config.n_genes:
        raise ValueError(
            f"[{cancer}] Gene count mismatch: expr has {expr.shape[1]} genes, "
            f"config expects {config.n_genes}."
        )

    df_for_model = expr.copy()
    df_for_model.insert(0, "identifier", df_for_model.index)

    emb_cols: list[str] | None = None
    all_embs: list[np.ndarray] = []
    all_ids: list[str] = []
    n_samples = len(df_for_model)

    for start in range(0, n_samples, batch_size):
        batch_df = df_for_model.iloc[start : start + batch_size]

        arr = preprocess_omic_for_model(batch_df, config)
        ids = tokenizer.batch_tokenize(arr)
        ids = jnp.asarray(ids, dtype=jnp.int32)

        outs = forward_fn.apply(parameters, rng, ids)
        emb = np.asarray(jax.device_get(outs["embeddings_4"].mean(axis=1)), dtype=np.float32)

        if emb_cols is None:
            emb_cols = [f"emb_{index}" for index in range(emb.shape[1])]

        batch_ids = batch_df["identifier"].tolist()
        out_df = pd.DataFrame(emb, columns=emb_cols)
        out_df.insert(0, "barcode", batch_ids)
        out_df.to_csv(tmp_csv, index=False, mode="a", header=(start == 0))

        if save_npy:
            all_embs.append(emb)
            all_ids.extend(batch_ids)

        if start % max(batch_size * 50, 1) == 0:
            print(f"[{cancer}] Processed {start}/{n_samples} samples", flush=True)

    tmp_csv.replace(out_csv)

    if save_npy:
        np.save(out_npy, np.concatenate(all_embs, axis=0))
        out_ids.write_text("\n".join(all_ids) + "\n")

    print(f"[{cancer}] Done. Wrote CSV: {out_csv}", flush=True)

    del data, expr, df_for_model
    gc.collect()


def preprocess_omic_for_model(df: pd.DataFrame, config) -> np.ndarray:
    from multiomics_open_research.common.preprocess import preprocess_omic  # noqa: PLC0415

    return preprocess_omic(df, config)


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    raw_root = args.raw_root.resolve()
    out_root = args.out_root.resolve()
    common_gene_list = args.common_gene_list.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()

    if args.cancers is None:
        tpm_files, skipped = discover_tcga_tpm_files(raw_root)
        if skipped:
            skipped_text = ", ".join(str(path) for path in skipped)
            print(f"Skipped noncanonical TPM file(s): {skipped_text}", flush=True)
    else:
        tpm_files = explicit_tpm_files(raw_root, args.cancers)

    if not tpm_files:
        raise FileNotFoundError(f"No TPM files found under {raw_root}")

    cancers = sorted(tpm_files)
    print(f"Found {len(cancers)} TCGA cancer type(s): {', '.join(cancers)}", flush=True)

    gene_order = load_gene_order(common_gene_list)
    print(f"Loaded {len(gene_order)} common genes from: {common_gene_list}", flush=True)

    parameters, forward_fn, tokenizer, config = load_model(checkpoint_dir, args.model_name)
    rng = jax.random.PRNGKey(0)

    for cancer in cancers:
        write_embeddings_for_cancer(
            cancer=cancer,
            tpm_path=tpm_files[cancer],
            out_root=out_root,
            gene_order=gene_order,
            parameters=parameters,
            forward_fn=forward_fn,
            tokenizer=tokenizer,
            config=config,
            rng=rng,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
            save_npy=args.save_npy,
        )


if __name__ == "__main__":
    main()
