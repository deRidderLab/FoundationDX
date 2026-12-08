"""Resume this checkpoint on the same prepared pretraining matrices."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
from m1000.training import Continuation,load_checkpoint,load_recovery,load_data,atomic_json,digest,sha256
from downstream import verify_export

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Directory with the original normalized train.npy and val.npy")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,required=True,help="Absolute total target, including the original 558k updates")
    p.add_argument("--minutes",type=float,default=230)
    a=p.parse_args()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Exact training resume requires one visible CUDA GPU")
    if a.steps<=558000 or a.steps%720 or a.minutes<5:raise ValueError("Use a target after 558k at an epoch boundary, and at least five minutes")
    verify_export()
    c=json.loads((ROOT/"config.json").read_text());meta=json.loads((ROOT/"training/resume.json").read_text())
    receipt=json.loads((ROOT/"training/data_manifest.json").read_text())
    for name in ["train.npy","val.npy"]:
        if sha256(a.data/name)!=receipt["files"][name]:raise ValueError(f"Exact resume requires the original prepared data: {name}")
    train,val=load_data(a.data,c)
    settings=dict(model_id="M1000_128d",start_step=558000,target_steps=a.steps,steps_per_epoch=720,validation_every=720,
                  checkpoint_every=7200,recovery_every=500,validation_seed=17,monitor="loss",mode="min",min_delta=0.0)
    code={str(f.relative_to(ROOT)):sha256(f) for f in [Path(__file__),*sorted((ROOT/"m1000").glob("*.py"))]}
    signature=digest(dict(config=c,settings=settings,code=code,data=receipt["files"],source=meta["source_sha256"]))
    origin=dict(path=str(ROOT/meta["source"]),sha256=meta["source_sha256"],step=558000,signature=meta["source_signature"],
                inherited_best=dict(path=str(ROOT/meta["best"]),sha256=meta["best_sha256"],step=meta["best_step"],signature=meta["best_signature"]))
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/"training.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved,_=load_recovery(a.output/"recovery",signature)
        if saved is None:saved,_=load_checkpoint(origin["path"],origin["signature"])
        atomic_json(a.output/"run.json",dict(signature=signature,settings=settings,source=origin))
        stopped=[]
        for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGUSR1]:signal.signal(sig,lambda *_:stopped.append(True))
        session=Continuation(saved,c,settings,a.output,signature,train,val,"cuda",origin)
        session.run(stop_requested=lambda:bool(stopped),max_seconds=(a.minutes-3)*60)

if __name__=="__main__":main()
