"""Frozen ARCHS4-normalized mutation evaluation: PMA and rank-16 bilinear."""
from __future__ import annotations
import argparse
import gc
import time
import pandas as pd
from threadpoolctl import threadpool_limits
from .common import *

# This worker runs in its own process. The old head module's absolute imports
# are resolved against its pinned vendor directory, not against study modules.
VENDOR=REPO/"fdx_1000epoch_lr1e-4/vendor"
sys.path.insert(0,str(VENDOR))
from common import safe_auc,safe_aupr,seed_everything
from downstream import eval_logreg_head,train_bilinear

HEADS=["pma_native","bilinear_rank16"]


def result_dir(model,step,cancer):return ROOT/"mutation"/model/f"step_{step:06d}"/cancer


def identity(record,cancer):
    return dict(protocol=method_signature(),checkpoint_sha256=record["checkpoint_sha256"],model_id=record["model_id"],
                step=record["step"],embedding_dim=record["embedding_dim"],cancer=cancer,normalization="frozen_ARCHS4_pretraining",
                data_sha256=sha256(ROOT/"prepared/mutation/done.json"),folds_sha256=sha256(ROOT/"prepared/fold_assignments.csv"),rank=16)


def saved_result(directory,head,test_ids,y_test,ident):
    meta=directory/f"{head}.json";pred=directory/f"{head}.predictions.csv.gz"
    if not meta.exists() or not pred.exists():return None
    m=read_json(meta)
    if m["identity"]!=ident:raise ValueError("Mutation result configuration differs")
    checked(pred,m["predictions_sha256"]);p=pd.read_csv(pred)
    if p.patient_id.tolist()!=test_ids or not np.array_equal(p.y.to_numpy(),y_test):raise ValueError("Held-out patient membership differs")
    probability=p.probability.to_numpy()
    if not np.isfinite(probability).all() or not ((probability>=0)&(probability<=1)).all():raise ValueError("Invalid saved probability")
    for k,fn in [("auc",safe_auc),("aupr",safe_aupr)]:
        if not np.isclose(m["metrics"][k],fn(y_test,probability),rtol=0,atol=1e-10):raise ValueError("Mutation metric does not reproduce")
    return m["metrics"]


def save_result(directory,head,test_ids,y_test,prob,metrics,ident):
    directory.mkdir(parents=True,exist_ok=True);path=directory/f"{head}.predictions.csv.gz"
    tmp=directory/f".{head}.{os.getpid()}.tmp"
    pd.DataFrame(dict(patient_id=test_ids,y=y_test,probability=prob)).to_csv(tmp,index=False,compression="gzip")
    os.replace(tmp,path)
    atomic_json(directory/f"{head}.json",dict(identity=ident,metrics=metrics,predictions_sha256=sha256(path)))


@torch.inference_mode()
def encode_cancer(adapter,x,indices):
    dim=adapter.record["embedding_dim"];tokens=np.empty((len(indices),19205,dim),np.float16);pooled=np.empty((len(indices),dim),np.float32)
    ids=torch.arange(19205,device=adapter.device)
    for start in range(0,len(indices),8):
        values=torch.as_tensor(np.array(x[indices[start:start+8]],copy=True),device=adapter.device)
        h=adapter.backbone.encode_tokens(values);z=adapter.pool(h,ids)[:,0]
        if not torch.isfinite(h).all() or not torch.isfinite(z).all():raise ValueError("Invalid frozen mutation features")
        tokens[start:start+len(h)]=h.half().cpu().numpy();pooled[start:start+len(h)]=z.cpu().numpy()
    return tokens,pooled


def run(model,step,cancer,pilot=False):
    verify_protocol();full_precision()
    folder=(ROOT/"pilots/mutation"/model) if pilot else result_dir(model,step,cancer)
    if complete(folder):return
    adapter,record=load_model(model,step);fingerprint=adapter.fingerprint(full=True);ident=identity(record,cancer)
    config=read_json(ROOT/"config/mutation.json");tasks=pd.read_csv(ROOT/"prepared/task_panel.csv")
    tasks=tasks[tasks.cancer.eq(cancer)];folds=pd.read_csv(ROOT/"prepared/fold_assignments.csv")
    if tasks.empty:raise ValueError("Unknown mutation cancer")
    patients=read_json(ROOT/"prepared/mutation/patients.json");indices=np.array([i for i,p in enumerate(patients) if p["cancer"]==cancer])
    ids=[patients[i]["patient"] for i in indices];lookup={p:i for i,p in enumerate(ids)}
    x=np.load(ROOT/"prepared/mutation/model_input.npy",mmap_mode="r")
    if pilot:tasks=tasks.iloc[:1]
    # Skip the full encoding when all fold/head results survived an interruption.
    needed=False
    for task in tasks.itertuples():
        tf=folds[folds.task_id.eq(task.task_id)]
        for fold in ([1] if pilot else [1,2,3,4,5]):
            te=tf[tf.fold.eq(fold)].sort_values("patient_id")
            for head in HEADS:
                if saved_result(folder/task.task_id/f"fold_{fold}",head,te.patient_id.tolist(),te.y.to_numpy(dtype=np.int64),ident) is None:needed=True
    started=time.monotonic();tokens=pooled=None
    if needed:
        status(f"mutation_{model}_{step}_{cancer}",phase="encoding",patients=len(indices),pilot=pilot)
        tokens,pooled=encode_cancer(adapter,x,indices)
        npz(folder/"pooled_features.npz",features=pooled,patients=np.array(ids))
    metrics=[]
    for task in tasks.itertuples():
        tf=folds[folds.task_id.eq(task.task_id)]
        for fold in ([1] if pilot else [1,2,3,4,5]):
            tr=tf[~tf.fold.eq(fold)].sort_values("patient_id");te=tf[tf.fold.eq(fold)].sort_values("patient_id")
            train_ids,test_ids=tr.patient_id.tolist(),te.patient_id.tolist();itr=np.array([lookup[p] for p in train_ids]);ite=np.array([lookup[p] for p in test_ids])
            ytr,yte=tr.y.to_numpy(dtype=np.int64),te.y.to_numpy(dtype=np.int64)
            if set(train_ids)&set(test_ids) or len(np.unique(ytr))!=2 or len(np.unique(yte))!=2:raise ValueError("Invalid outer mutation fold")
            directory=folder/task.task_id/f"fold_{fold}"
            for head in HEADS:
                prior=saved_result(directory,head,test_ids,yte,ident)
                if prior is not None:metrics.append(prior);continue
                status(f"mutation_{model}_{step}_{cancer}",phase="fitting",task=task.task_id,fold=fold,head=head,pilot=pilot)
                seed_everything(0,True,require_torch=True);torch.set_num_threads(4)
                with threadpool_limits(limits=4):
                    if head=="pma_native":
                        probability,extra=eval_logreg_head(pooled[itr],ytr,pooled[ite],yte,config,feature_standardize=False,outdir=None)
                    else:
                        probability,best,inner=train_bilinear(tokens[itr],ytr,tokens[ite],yte,config,None)
                        if best["rank"]!=16:raise ValueError("Bilinear rank changed")
                        extra=dict(rank=16,lr=best["lr"],inner_auc=inner)
                values=dict(model_id=model,embedding_dim=MODELS[model],step=step,seed=0,cancer=cancer,task_id=task.task_id,target=task.target,
                            fold=fold,head=head,n_train=len(ytr),n_test=len(yte),n_pos=int(yte.sum()),prevalence=float(yte.mean()),
                            auc=safe_auc(yte,probability),aupr=safe_aupr(yte,probability))
                for key,value in extra.items():
                    if key in values and values[key]!=value:raise ValueError(f"Conflicting downstream metadata: {key}")
                    values[key]=value
                if not np.isfinite([values["auc"],values["aupr"]]).all():raise ValueError("Invalid mutation score")
                save_result(directory,head,test_ids,yte,probability,values,ident);metrics.append(values)
                del probability;gc.collect();torch.cuda.empty_cache()
    expected=len(tasks)*(1 if pilot else 5)*2
    if len(metrics)!=expected or len({(r["task_id"],r["fold"],r["head"]) for r in metrics})!=expected:raise ValueError("Incomplete cancer mutation results")
    if adapter.fingerprint(full=True)!=fingerprint:raise ValueError("Downstream training changed frozen encoder weights")
    write_csv(folder/"fold_metrics.csv",metrics)
    files=[str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p.name!="done.json"]
    receipt(folder,files,source=record,identity=ident,fold_head_results=expected,pilot=pilot,model_fingerprint=fingerprint,
            elapsed_seconds=time.monotonic()-started,transient_token_bytes=len(indices)*19205*MODELS[model]*2,token_cache_retained=False)
    status(f"mutation_{model}_{step}_{cancer}",phase="complete",fold_head_results=expected,pilot=pilot,elapsed_seconds=time.monotonic()-started)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=MODELS);p.add_argument("step",type=int);p.add_argument("cancer");p.add_argument("--pilot",action="store_true")
    a=p.parse_args();run(a.model,a.step,a.cancer,a.pilot)
