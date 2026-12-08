"""Portable loading and frozen feature extraction for M1000 128D at 558k."""
from __future__ import annotations
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import pandas as pd
import torch
from m1000.model import AxisSSL

ROOT=Path(__file__).resolve().parent
CHECKPOINT="checkpoints/M1000_128D_step_558000.pt"
INPUT_SCALES=("tpm","log1p","standardized")


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def verify_export():
    manifest=json.loads((ROOT/"EXPORT_MANIFEST.json").read_text())
    for name,expected in manifest["files"].items():
        if sha256(ROOT/name)!=expected:raise ValueError(f"Export file changed: {name}")
    return manifest


@lru_cache(maxsize=1)
def gene_names():
    names=tuple((ROOT/"metadata/gene_names.txt").read_text().splitlines())
    if len(names)!=19205 or len(set(names))!=len(names):raise ValueError("Invalid model gene order")
    return names


@lru_cache(maxsize=1)
def normalization_statistics():
    data=json.loads((ROOT/"metadata/preprocessing.json").read_text())["standardization"]
    mean,std=np.asarray(data["mean"],np.float64),np.asarray(data["std"],np.float64)
    if mean.shape!=(19205,) or std.shape!=mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError("Invalid frozen pretraining statistics")
    mean.setflags(write=False);std.setflags(write=False)
    return mean,std


def normalize_expression(values,*,input_scale):
    """Input is [samples, 19205] in gene_names() order; never fit new statistics."""
    if input_scale not in INPUT_SCALES:raise ValueError(f"input_scale must be one of {INPUT_SCALES}")
    x=np.asarray(values,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=19205:raise ValueError("Expected [samples, 19205] in the supplied model gene order")
    if not np.isfinite(x).all():raise ValueError("Expression contains NaN or infinity")
    if input_scale=="standardized":return np.array(x,copy=True)
    if (x<0).any():raise ValueError("TPM/log1p inputs must be nonnegative; use standardized for already centered inputs")
    if input_scale=="tpm":x=np.log1p(x).astype(np.float32)
    mean,std=normalization_statistics()
    result=((x.astype(np.float64)-mean)/std).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError("Normalization produced nonfinite values")
    return result


def prepare_expression(frame,*,input_scale,gene_format="symbols"):
    """Align a samples-by-genes DataFrame, reject missing genes, and normalize."""
    if not isinstance(frame,pd.DataFrame):raise TypeError("Pass a pandas DataFrame with gene identifiers as columns")
    names=[str(c) for c in frame.columns]
    if len(set(names))!=len(names):raise ValueError("Input contains duplicate gene column names")
    if gene_format=="symbols":required=list(gene_names())
    elif gene_format=="ensembl":
        names=[s.split(".",1)[0] if s.startswith("ENSG") else s for s in names]
        if len(set(names))!=len(names):raise ValueError("Ensembl columns are duplicated after removing version suffixes")
        with (ROOT/"metadata/genes.csv").open(newline="") as f:rows=list(csv.DictReader(f))
        if [r["model_gene_name"] for r in rows]!=list(gene_names()):raise ValueError("Ensembl lookup differs from model gene order")
        required=[r["ensembl_gene_id"] for r in rows]
    else:raise ValueError("gene_format must be symbols or ensembl")
    lookup={name:i for i,name in enumerate(names)};missing=[name for name in required if name not in lookup]
    if missing:raise ValueError(f"Missing {len(missing)} required model genes; examples: {', '.join(missing[:10])}. No genes were imputed.")
    values=frame.iloc[:,[lookup[name] for name in required]].to_numpy(dtype=np.float32)
    return normalize_expression(values,input_scale=input_scale)


def load_model(*,device="cpu",frozen=True):
    """Return the complete native model, in eval mode, with all 558k weights."""
    manifest=json.loads((ROOT/"EXPORT_MANIFEST.json").read_text())
    for name in [CHECKPOINT,"config.json","metadata/gene_names.txt","metadata/preprocessing.json","metadata/genes.csv"]:
        if sha256(ROOT/name)!=manifest["files"][name]:raise ValueError(f"Export file changed: {name}")
    saved=torch.load(ROOT/CHECKPOINT,map_location="cpu",weights_only=True)
    config=json.loads((ROOT/"config.json").read_text())
    if saved["model_id"]!="M1000_128d" or saved["step"]!=558000 or saved["seed"]!=0:raise ValueError("Wrong checkpoint identity")
    if saved["model_config"]!=config["model_config"] or saved["arm_config"]!=config["arm_config"] or saved["loss_config"]!=config["loss"]:
        raise ValueError("Checkpoint and model configuration differ")
    if saved["model_config"]["d_model"]!=128 or saved["arm_config"]["slots"]!=1:raise ValueError("Wrong embedding width or PMA slot count")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=AxisSSL(saved["model_config"],saved["arm_config"],saved["loss_config"],False)
    model.load_state_dict(saved["training_state_dict"],strict=True)
    return model.float().to(device).eval().requires_grad_(not frozen)


def iter_embeddings(model,values,*,batch_size=4,return_tokens=False):
    """Yield FP32 NumPy PMA features and optional full contextual tokens."""
    if model.training:raise ValueError("Call model.eval() before frozen embedding extraction")
    if batch_size<1:raise ValueError("batch_size must be positive")
    values=np.asarray(values,dtype=np.float32)
    if values.ndim!=2 or values.shape[1]!=19205:raise ValueError("Expected normalized [samples, 19205] model inputs")
    device=next(model.parameters()).device
    for start in range(0,len(values),batch_size):
        end=min(start+batch_size,len(values));current=np.array(values[start:end],copy=True)
        if not np.isfinite(current).all():raise ValueError("Nonfinite normalized model inputs")
        with torch.inference_mode():
            x=torch.from_numpy(current).to(device)
            tokens=model.backbone.encode_tokens(x)
            pooled=model.backbone.global_encoder.pma(tokens)[:,0,:]
            if not torch.isfinite(tokens).all() or not torch.isfinite(pooled).all():raise ValueError("Nonfinite model embeddings")
            result=dict(start=start,end=end,pooled=pooled.cpu().numpy().copy())
            if return_tokens:result["tokens"]=tokens.cpu().numpy().copy()
        # Yield outside inference_mode so downstream classifier training retains gradients.
        yield result
