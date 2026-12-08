#!/usr/bin/env python3
"""Extract cached BulkFormer embeddings for TCGA Figure 2 baselines.

This script is a non-notebook version of ``bulkformer_extract_feature.ipynb``.
It aligns the FoundationDX TCGA expression matrix, which uses gene symbols, to
BulkFormer's Ensembl-gene vocabulary through ``bulkformer_gene_info.csv``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any


TCGA12 = lambda x: str(x).strip()[:12]


def default_root() -> Path:
    return Path(__file__).resolve().parent


def parse_cancers(value: str | None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    return [x.strip() for x in value.split(",") if x.strip()]


def load_expression(path: Path):
    import pandas as pd

    df = pd.read_csv(path)
    df = df.rename(columns={"Unnamed: 0": "barcode", "cancer": "cancer_type"})
    if "barcode" not in df.columns:
        if "patient_id" in df.columns:
            df["barcode"] = df["patient_id"].astype(str)
        else:
            raise ValueError(f"{path} must contain Unnamed: 0, barcode, or patient_id")
    if "cancer_type" not in df.columns:
        raise ValueError(f"{path} must contain cancer or cancer_type")
    df["barcode"] = df["barcode"].astype(str)
    df["patient_id"] = df["barcode"].map(TCGA12)
    df["cancer_type"] = df["cancer_type"].astype(str).str.strip()
    df = df.drop(columns=["Unnamed: 0.1"], errors="ignore")
    return df


def build_alignment(gene_info_path: Path, expression_columns: list[str]) -> tuple[list[str], list[str | None], dict[str, Any]]:
    import pandas as pd

    gene_info = pd.read_csv(gene_info_path, usecols=["gene_symbol", "ensg_id"])
    gene_info["gene_symbol"] = gene_info["gene_symbol"].astype(str)
    gene_info["ensg_id"] = gene_info["ensg_id"].astype(str)

    expr_cols = set(expression_columns)
    stripped_ensg_to_col = {
        str(col).split(".", 1)[0]: col for col in expression_columns if str(col).startswith("ENSG")
    }
    source_cols: list[str | None] = []
    source_kind_counts = {"ensg": 0, "symbol": 0, "missing": 0}
    for row in gene_info.itertuples(index=False):
        source = None
        if row.ensg_id in expr_cols:
            source = row.ensg_id
            source_kind_counts["ensg"] += 1
        elif row.ensg_id in stripped_ensg_to_col:
            source = stripped_ensg_to_col[row.ensg_id]
            source_kind_counts["ensg"] += 1
        elif row.gene_symbol in expr_cols:
            source = row.gene_symbol
            source_kind_counts["symbol"] += 1
        else:
            source_kind_counts["missing"] += 1
        source_cols.append(source)

    gene_order = gene_info["ensg_id"].tolist()
    stats = {
        "n_bulkformer_genes": int(len(gene_order)),
        "n_expression_columns": int(len(expression_columns)),
        "n_matched_by_ensg": int(source_kind_counts["ensg"]),
        "n_matched_by_symbol": int(source_kind_counts["symbol"]),
        "n_missing": int(source_kind_counts["missing"]),
        "mask_prob": float(source_kind_counts["missing"] / max(len(gene_order), 1)),
        "duplicate_gene_symbols_in_bulkformer_info": int(gene_info["gene_symbol"].duplicated().sum()),
        "mapping_policy": (
            "For each BulkFormer Ensembl gene, use an exact/stripped Ensembl expression column if present; "
            "otherwise use the matching gene_symbol column. BulkFormer rows with duplicate symbols reuse the "
            "same source expression column. Missing genes are filled with -10."
        ),
    }
    return gene_order, source_cols, stats


def align_expression_for_bulkformer(df, source_cols: list[str | None], apply_log1p: bool):
    import numpy as np
    import pandas as pd

    out = np.full((len(df), len(source_cols)), -10.0, dtype=np.float32)
    present = [(idx, col) for idx, col in enumerate(source_cols) if col is not None]
    if not present:
        return out
    target_idx = [idx for idx, _ in present]
    source_names = [col for _, col in present]
    values = df.loc[:, source_names].apply(lambda col: pd.to_numeric(col, errors="coerce")).to_numpy(dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    if apply_log1p:
        if np.nanmin(values) <= -1.0:
            raise ValueError("Cannot apply log1p to expression values <= -1")
        values = np.log1p(values).astype(np.float32)
    out[:, target_idx] = values
    return out


def load_bulkformer_model(args, device: str):
    import torch
    from torch_geometric.typing import SparseTensor

    bulkformer_root = Path(args.bulkformer_root).resolve()
    sys.path.insert(0, str(bulkformer_root))
    from model.config import model_params
    from utils.BulkFormer import BulkFormer

    graph_edges = torch.load(args.graph_path, map_location="cpu", weights_only=False)
    weights = torch.load(args.graph_weights_path, map_location="cpu", weights_only=False)
    graph = SparseTensor(row=graph_edges[1], col=graph_edges[0], value=weights).t().to(device)
    gene_emb = torch.load(args.gene_embedding_path, map_location="cpu", weights_only=False)

    params = dict(model_params)
    params["graph"] = graph
    params["gene_emb"] = gene_emb
    model = BulkFormer(**params).to(device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = OrderedDict()
    for key, value in checkpoint.items():
        state_dict[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(state_dict)
    model.eval()
    return model, params


def load_interested_gene_idx(path: Path | None):
    if path is None:
        return None
    import numpy as np
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().numpy()
    return np.asarray(obj, dtype=int).tolist()


def extract_embeddings(model, expr_array, args, device: str, mask_prob: float, interested_gene_idx: list[int] | None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from tqdm import tqdm

    expr_tensor = torch.tensor(expr_array, dtype=torch.float32)
    loader = DataLoader(TensorDataset(expr_tensor), batch_size=int(args.batch_size), shuffle=False)
    chunks = []
    autocast_enabled = str(device).startswith("cuda")
    autocast_device = "cuda" if autocast_enabled else "cpu"
    with torch.no_grad(), torch.amp.autocast(autocast_device, enabled=autocast_enabled):
        for (xb,) in tqdm(loader, total=len(loader), desc="BulkFormer batches"):
            xb = xb.to(device)
            gene_emb = model(xb, mask_prob=mask_prob, output_expr=False).detach().cpu().numpy()
            if interested_gene_idx is not None:
                gene_emb = gene_emb[:, interested_gene_idx, :]
            if args.aggregate == "max":
                final_emb = np.max(gene_emb, axis=1)
            elif args.aggregate == "median":
                final_emb = np.median(gene_emb, axis=1)
            elif args.aggregate == "all":
                final_emb = np.max(gene_emb, axis=1) + np.mean(gene_emb, axis=1) + np.median(gene_emb, axis=1)
            else:
                final_emb = np.mean(gene_emb, axis=1)
            chunks.append(final_emb.astype(np.float32))
            del gene_emb, xb
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return np.vstack(chunks)


def write_embeddings(out_path: Path, barcodes: list[str], patient_ids: list[str], embeddings) -> None:
    import pandas as pd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [f"emb_{idx}" for idx in range(embeddings.shape[1])]
    out = pd.DataFrame(embeddings, columns=cols)
    out.insert(0, "patient_id", patient_ids)
    out.insert(0, "barcode", barcodes)
    out.to_csv(out_path, index=False)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def main() -> int:
    root = default_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--bulkformer-root", default=str(root))
    parser.add_argument("--expression-path", required=True)
    parser.add_argument("--output-root", default=str(root / "ourRun"))
    parser.add_argument("--checkpoint", default=str(root / "model" / "bulkformer_147M.pt"))
    parser.add_argument("--gene-info", default=str(root / "data" / "bulkformer_gene_info.csv"))
    parser.add_argument("--graph-path", default=str(root / "data" / "G_tcga.pt"))
    parser.add_argument("--graph-weights-path", default=str(root / "data" / "G_tcga_weight.pt"))
    parser.add_argument("--gene-embedding-path", default=str(root / "data" / "esm2_feature_concat.pt"))
    parser.add_argument("--interested-gene-list", default=str(root / "data" / "interested_gene_list.pt"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--aggregate", default="mean", choices=["mean", "max", "median", "all"])
    parser.add_argument("--cancers", default=None, help="Comma-separated cancer codes to extract. Default: all cancers.")
    parser.add_argument("--max-samples-per-cancer", type=int, default=None)
    parser.add_argument("--no-log1p", action="store_true", help="Disable log1p transform before BulkFormer inference.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and write no embeddings.")
    args = parser.parse_args()

    import numpy as np
    import torch

    expression_path = Path(args.expression_path)
    output_root = Path(args.output_root)
    args.bulkformer_root = Path(args.bulkformer_root)
    args.checkpoint = Path(args.checkpoint)
    args.gene_info = Path(args.gene_info)
    args.graph_path = Path(args.graph_path)
    args.graph_weights_path = Path(args.graph_weights_path)
    args.gene_embedding_path = Path(args.gene_embedding_path)
    args.interested_gene_list = None if not args.interested_gene_list else Path(args.interested_gene_list)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "BulkFormer extraction requested CUDA, but torch cannot see a GPU. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )

    df = load_expression(expression_path)
    metadata_cols = {"barcode", "patient_id", "cancer_type", "patient_id", "cancer", "Unnamed: 0", "Unnamed: 0.1"}
    expression_columns = [c for c in df.columns if c not in metadata_cols]
    gene_order, source_cols, align_stats = build_alignment(args.gene_info, expression_columns)
    selected_cancers = parse_cancers(args.cancers) or sorted(df["cancer_type"].unique().tolist())
    interested_gene_idx = load_interested_gene_idx(args.interested_gene_list)
    if interested_gene_idx is not None:
        max_idx = max(interested_gene_idx) if interested_gene_idx else -1
        if max_idx >= len(gene_order):
            raise ValueError(f"interested gene index {max_idx} exceeds BulkFormer gene count {len(gene_order)}")

    manifest: dict[str, Any] = {
        "model": "bulkformer_tcga",
        "family": "bulkformer_cached",
        "checkpoint": str(args.checkpoint),
        "bulkformer_root": str(Path(args.bulkformer_root).resolve()),
        "expression_path": str(expression_path),
        "output_root": str(output_root),
        "device": device,
        "batch_size": int(args.batch_size),
        "aggregate": args.aggregate,
        "apply_log1p": not bool(args.no_log1p),
        "gene_info": str(args.gene_info),
        "graph_path": str(args.graph_path),
        "graph_weights_path": str(args.graph_weights_path),
        "gene_embedding_path": str(args.gene_embedding_path),
        "interested_gene_list": str(args.interested_gene_list) if args.interested_gene_list else None,
        "n_interested_genes": None if interested_gene_idx is None else int(len(interested_gene_idx)),
        "alignment": align_stats,
        "cancers": {},
    }

    print(json.dumps({k: manifest[k] for k in ["model", "device", "aggregate", "batch_size", "alignment"]}, indent=2))
    if args.dry_run:
        write_json(output_root / "manifest.json", manifest)
        print(f"[DRY-RUN] wrote {output_root / 'manifest.json'}")
        return 0

    expected_paths = {
        cancer: output_root / cancer / f"{cancer}_bulkformer_embeddings.csv"
        for cancer in selected_cancers
    }
    if not args.overwrite and expected_paths and all(path.exists() for path in expected_paths.values()):
        for cancer, out_path in expected_paths.items():
            manifest["cancers"][cancer] = {"status": "exists", "path": str(out_path)}
        write_json(output_root / "manifest.json", manifest)
        np.savetxt(output_root / "bulkformer_gene_order.txt", np.asarray(gene_order, dtype=str), fmt="%s")
        print(f"[OK] all BulkFormer cache files already exist under {output_root}; no model load needed")
        return 0

    model, model_params = load_bulkformer_model(args, device)
    manifest["model_params"] = {k: v for k, v in model_params.items() if k not in {"graph", "gene_emb"}}

    for cancer in selected_cancers:
        sub = df[df["cancer_type"].eq(cancer)].drop_duplicates("patient_id", keep="first").sort_values("patient_id")
        if args.max_samples_per_cancer is not None:
            sub = sub.head(int(args.max_samples_per_cancer))
        if sub.empty:
            print(f"[SKIP] {cancer}: no samples")
            continue
        out_path = output_root / cancer / f"{cancer}_bulkformer_embeddings.csv"
        if out_path.exists() and not args.overwrite:
            print(f"[SKIP] {cancer}: {out_path} exists")
            manifest["cancers"][cancer] = {"status": "exists", "path": str(out_path)}
            continue
        expr = align_expression_for_bulkformer(sub, source_cols, apply_log1p=not bool(args.no_log1p))
        embeddings = extract_embeddings(model, expr, args, device, align_stats["mask_prob"], interested_gene_idx)
        write_embeddings(out_path, sub["barcode"].astype(str).tolist(), sub["patient_id"].astype(str).tolist(), embeddings)
        manifest["cancers"][cancer] = {
            "status": "written",
            "path": str(out_path),
            "n_samples": int(len(sub)),
            "embedding_dim": int(embeddings.shape[1]),
            "expression_shape": [int(x) for x in expr.shape],
            "embedding_shape": [int(x) for x in embeddings.shape],
        }
        print(f"[OK] {cancer}: wrote {out_path} shape={embeddings.shape}")
        del expr, embeddings
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    write_json(output_root / "manifest.json", manifest)
    np.savetxt(output_root / "bulkformer_gene_order.txt", np.asarray(gene_order, dtype=str), fmt="%s")
    print(f"[OK] wrote {output_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
