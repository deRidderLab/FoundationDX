from __future__ import annotations
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent
AXIS=REPO/"fdx_axis_study"
EXT=AXIS/"extended_probes"
DATA=REPO/"fdx_pretraining_study/prepared"
PORTABLE=REPO/"exports/m1000_training_2026-10-20"
PYTHON=sys.executable
DOC_PYTHON=sys.executable
STEPS=[0,1800,3600,7200,18000,36000,45000,54000,63000,72000]
MODELS={"M1000_64d":64,"M1000_128d":128}
sys.path.insert(0,str(PORTABLE))
from m1000.io import atomic_json,atomic_torch,digest,read_json,sha256
from m1000.model import AxisSSL,setup
from m1000.masks import MultiMasks
from m1000.order import BatchOrder
from m1000.update import recover,restore,set_config,step_batch,equal_state


def npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def write_csv(path,rows):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    opener=gzip.open if path.suffix==".gz" else open
    with opener(tmp,"wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def csv_rows(path):
    opener=gzip.open if str(path).endswith(".gz") else open
    with opener(path,"rt",newline="") as f:return list(csv.DictReader(f))


def checked(path,checksum):
    if sha256(path)!=checksum:raise ValueError(f"Fingerprint changed: {path}")
    return Path(path)


def full_precision():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


def cfg(model):return read_json(ROOT/"config"/f"{model}.json")


def training_identity():
    paths=[PORTABLE/"train.py",*sorted((PORTABLE/"m1000").glob("*.py")),*(ROOT/"config").glob("M1000*.json")]
    return digest({str(p.relative_to(REPO)):sha256(p) for p in paths})


def source_checkpoint(model,step):
    if model not in MODELS or step not in STEPS:raise ValueError("Unknown model or step")
    if model=="M1000_64d" and step<=36000:
        p=AXIS/"runs/M1000/checkpoints"/f"step_{step:06d}/checkpoint.pt"
        r=p.parent/"ready.json"
        if not p.exists() or not r.exists():return None
        checksum=read_json(r)["files"]["checkpoint.pt"]
    else:
        p=ROOT/"runs"/model/"checkpoints"/f"step_{step:06d}.pt";r=p.with_suffix(".json")
        if not p.exists() or not r.exists():return None
        checksum=read_json(r)["sha256"]
    return dict(model_id=model,embedding_dim=MODELS[model],arm="M1000",step=step,seed=0,
                checkpoint=str(p),checkpoint_sha256=checksum,model_config=cfg(model)["model_config"],
                arm_config=cfg(model)["arm_config"],loss_config=cfg(model)["loss"])


def load_model(model,step,device="cuda"):
    r=source_checkpoint(model,step)
    if r is None:raise FileNotFoundError(f"Checkpoint pending: {model}/{step}")
    checked(r["checkpoint"],r["checkpoint_sha256"])
    c=cfg(model);setup(0)
    m=AxisSSL(c["model_config"],c["arm_config"],c["loss"],False)
    saved=torch.load(r["checkpoint"],map_location="cpu",weights_only=False)
    # Original axis checkpoints pin the loss in config.json, rather than in
    # every checkpoint payload. New portable checkpoints store it explicitly.
    loss=(read_json(AXIS/"config.json")["loss"] if model=="M1000_64d" and step<=36000
          else saved["loss_config"])
    if (saved["step"]!=step or saved["seed"]!=0 or saved["model_config"]!=c["model_config"]
            or saved["arm_config"]!=c["arm_config"] or loss!=c["loss"]):
        raise ValueError("Checkpoint configuration differs from registry")
    m.load_state_dict(saved["training_state_dict"],strict=True);m.to(device).eval().requires_grad_(False)
    from fdx_axis_study.extended_probes.models import Adapter
    return Adapter(m,dict(r,arm="M1000"),None),r


def result_folder(model,step):return ROOT/"probes"/model/f"step_{step:06d}"


def receipt(folder,files,**meta):
    folder=Path(folder)
    r=dict(**meta,files={n:sha256(folder/n) for n in files},time=time.time(),job=os.environ.get("SLURM_JOB_ID"))
    atomic_json(folder/"done.json",r);return r


def complete(folder,verify=True):
    p=Path(folder)/"done.json"
    if not p.exists():return None
    r=read_json(p)
    if verify:
        for n,h in r["files"].items():checked(Path(folder)/n,h)
    return r


def status(name,**values):
    r=dict(time=time.time(),job=os.environ.get("SLURM_JOB_ID"),**values)
    atomic_json(ROOT/"status"/f"{name}.json",r);print(dict(worker=name,**r),flush=True)


def method_signature():return read_json(ROOT/"protocol.json")["signature"]


def verify_protocol():
    p=read_json(ROOT/"protocol.json")
    for name,h in p["sources"].items():checked(REPO/name,h)
    for folder,manifest in [(AXIS/"prepared","receipt.json"),(EXT/"pan_cancer_probe3","prepared.json"),
                            (EXT/"pan_cancer_probe4","prepared.json"),(ROOT/"prepared/mutation","done.json")]:
        for name,h in read_json(folder/manifest)["files"].items():checked(folder/name,h)
    return p
