"""Stream a samples-by-genes CSV to native PMA features and optional tokens."""
from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from downstream import ROOT,CHECKPOINT,INPUT_SCALES,gene_names,iter_embeddings,load_model,prepare_expression,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expression",type=Path,required=True,help="CSV or CSV.gz; rows are samples and columns are genes")
    p.add_argument("--sample-column",help="Optional column preserved as sample IDs; otherwise row numbers are used")
    p.add_argument("--gene-format",choices=["symbols","ensembl"],default="symbols")
    p.add_argument("--input-scale",choices=INPUT_SCALES,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--device",default="auto",help="auto, cpu, cuda or cuda:0")
    p.add_argument("--batch-size",type=int,default=4);p.add_argument("--num-threads",type=int,default=4)
    p.add_argument("--save-tokens",action="store_true",help="Also save per-batch [batch,19205,128] token arrays")
    p.add_argument("--token-dtype",choices=["float32","float16"],default="float32",help="Storage precision only; model inference remains FP32")
    a=p.parse_args()
    if a.batch_size<1 or a.num_threads<1:p.error("batch-size and num-threads must be positive")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):p.error("output-dir is not empty; choose a new directory")
    torch.set_num_threads(a.num_threads);device=("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    opener=gzip.open if a.expression.name.endswith(".gz") else open
    with opener(a.expression,"rt",newline="") as f:header=next(csv.reader(f))
    if len(set(header))!=len(header):raise ValueError("Duplicate CSV headers; supply one column per gene")
    if a.sample_column and a.sample_column not in header:raise ValueError(f"Sample column not found: {a.sample_column}")
    model=load_model(device=device);a.output_dir.mkdir(parents=True,exist_ok=True)
    if a.save_tokens:(a.output_dir/"tokens").mkdir(exist_ok=True)
    pooled=[];sample_ids=[];shards=[];offset=0
    dtype={a.sample_column:str} if a.sample_column else None
    for frame in pd.read_csv(a.expression,chunksize=a.batch_size,dtype=dtype):
        ids=frame[a.sample_column].astype(str).tolist() if a.sample_column else [str(i) for i in range(offset,offset+len(frame))]
        x=prepare_expression(frame.drop(columns=[a.sample_column]) if a.sample_column else frame,input_scale=a.input_scale,gene_format=a.gene_format)
        batch=next(iter_embeddings(model,x,batch_size=a.batch_size,return_tokens=a.save_tokens))
        pooled.append(batch["pooled"]);sample_ids.extend(ids)
        if a.save_tokens:
            name=f"tokens/part_{offset:08d}.npy";np.save(a.output_dir/name,batch["tokens"].astype(a.token_dtype),allow_pickle=False)
            shards.append(dict(file=name,row_start=offset,row_end=offset+len(frame),shape=list(batch["tokens"].shape),dtype=a.token_dtype))
        offset+=len(frame)
        print(f"Encoded {offset} samples",flush=True)
    if not pooled:raise ValueError("The expression file has no samples")
    features=np.concatenate(pooled);np.save(a.output_dir/"pooled_pma.npy",features,allow_pickle=False)
    with (a.output_dir/"samples.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["row_index","sample_id"]);writer.writerows(enumerate(sample_ids))
    (a.output_dir/"gene_names.txt").write_text("\n".join(gene_names())+"\n")
    info=dict(model_id="M1000_128d",step=558000,seed=0,embedding_dim=128,pma_slots=1,readout="raw pretrained PMA; no projector",
              checkpoint_sha256=sha256(ROOT/CHECKPOINT),source_expression=str(a.expression.resolve()),input_scale=a.input_scale,
              gene_format=a.gene_format,normalization="frozen ARCHS4 pretraining statistics" if a.input_scale!="standardized" else "supplied standardized values",
              device=str(device),inference_dtype="float32",tf32=False,pooled_shape=list(features.shape),tokens=shards,
              sample_order="Preserved from the supplied CSV; no automatic patient deduplication or ID truncation")
    (a.output_dir/"metadata.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(dict(output=str(a.output_dir.resolve()),pooled_shape=list(features.shape)),indent=2))


if __name__=="__main__":main()
