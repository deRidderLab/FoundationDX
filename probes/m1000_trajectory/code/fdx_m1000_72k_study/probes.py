"""The current four probes, with native 64D/128D readouts and frozen cohorts."""
from __future__ import annotations
import argparse
import time
from threadpoolctl import threadpool_limits
from .common import *
from fdx_axis_study.math import (collection_pathway_counts,token_grams,cosine_from_gram,class_pairs)
from fdx_axis_study.statistics import (P1_METRICS,P2_METRICS,PAIR_LABELS,pathway_means,pathway_support,
                                      hit_metrics,mean_bootstrap,distance_bootstrap,interval)
from fdx_axis_study.pathways import load_pathways
from fdx_axis_study.extended_probes.pan_cancer_probe3 import fit_recovery
from fdx_axis_study.extended_probes.pan_cancer_probe4 import native_matrix,backgrounds


def row(probe,metric,value,draws=None,**metadata):
    lo,hi=interval(draws) if draws is not None else (None,None)
    return dict(probe=probe,metric=metric,value=float(value),lower=lo,upper=hi,**metadata)


def p12(adapter,record,folder,signature):
    if complete(folder):return
    model,step=record["model_id"],record["step"];dim=record["embedding_dim"]
    patients=read_json(AXIS/"prepared/patients.json");x=np.load(AXIS/"prepared/model_input.npy",mmap_mode="r")
    pan=np.load(AXIS/"prepared/pan_cancer_indices.npy");coad=np.load(AXIS/"prepared/coad_indices.npy")
    pan_lookup={int(v):i for i,v in enumerate(pan)};coad_lookup={int(v):i for i,v in enumerate(coad)}
    labels=np.array([int(patients[int(i)]["cms"][3:])-1 for i in coad]);cancers=np.array([patients[int(i)]["cancer"] for i in pan])
    membership,collections,names=load_pathways()
    devices={c:torch.as_tensor(membership[collections==c],device=adapter.device) for c in np.unique(collections)}
    hits=np.empty((len(pan),len(membership)),np.float64);counts=np.empty_like(hits,dtype=np.int64);chance=np.empty_like(hits)
    token_coad=torch.empty((len(coad),x.shape[1],dim),dtype=torch.float32,device=adapter.device)
    pooled=np.empty((len(coad),dim),np.float32);ids=torch.arange(x.shape[1],device=adapter.device);quality=[]
    with torch.inference_mode():
        for i,p in enumerate(patients):
            h=adapter.backbone.encode_tokens(torch.as_tensor(np.array(x[i:i+1],copy=True),device=adapter.device))
            if not torch.isfinite(h).all():raise ValueError("Nonfinite full-profile contextual tokens")
            if i in coad_lookup:
                j=coad_lookup[i];token_coad[j]=h[0];pooled[j]=adapter.pool(h,ids)[0,0].cpu().numpy()
            if i in pan_lookup:
                j=pan_lookup[i]
                a,b,c,q=collection_pathway_counts(h[0],membership,collections,k=20,block=256,threshold=1e-12,membership_devices=devices)
                if any(v["invalid_genes"] for v in q["collections"].values()):raise ValueError("Invalid annotated gene token")
                hits[j],counts[j],chance[j]=a,b,c
                if j<2:quality.append(dict(patient=p["patient"],**q))
            if (i+1)%128==0:status(f"probes_{model}_{step}",phase="probe1_2",patients=i+1,total=len(patients))
        gram,_=token_grams(token_coad,torch.zeros((x.shape[1],dim),dtype=torch.float64,device=adapter.device),8192)
        small=token_coad[:3].double().reshape(3,-1)
        np.testing.assert_allclose(gram[:3,:3],(small@small.T).cpu().numpy(),rtol=2e-12,atol=2e-8)
        del token_coad,small
    torch.cuda.empty_cache()
    with np.load(AXIS/"prepared/bootstrap.npz") as f:wp,wc=f["pan"],f["coad"]
    labels_c,basic,observed,expected=pathway_means(hits,counts,chance,collections)
    basic=np.concatenate([basic,pathway_support(observed,expected,collections)],axis=-1)
    summary=[];boots={};cancer_summary=[]
    with threadpool_limits(limits=4):
        # Equal 32-patient cancer strata make this identical to the explicit macro mean.
        point,draws=mean_bootstrap(basic,wp);pmetrics=hit_metrics(point);bmetrics=hit_metrics(draws)
        explicit=np.mean([basic[cancers==c].mean(0) for c in sorted(set(cancers))],axis=0)
        np.testing.assert_allclose(point,explicit,rtol=1e-12,atol=1e-12)
        for j,c in enumerate(labels_c):
            for k,metric in enumerate(P1_METRICS):
                summary.append(row(1,metric,pmetrics[j,k],bmetrics[:,j,k],collection=c,cohort="balanced_pan_cancer",group="overall"))
                boots[f"p1_{c}_{metric}"]=bmetrics[:,j,k]
        for c in sorted(set(cancers)):
            selected=np.flatnonzero(cancers==c);point,draws=mean_bootstrap(basic,wp,selected)
            pm,bm=hit_metrics(point),hit_metrics(draws)
            for j,collection in enumerate(labels_c):
                for k,metric in enumerate(P1_METRICS):
                    cancer_summary.append(row(1,metric,pm[j,k],bm[:,j,k],collection=collection,cancer=c,patients=32))
        distances={"full_tokens":cosine_from_gram(gram),"pooled_pma":cosine_from_gram(pooled.astype(np.float64)@pooled.astype(np.float64).T)}
        for representation,d in distances.items():
            matrix,macro=class_pairs(d,labels);points=np.r_[macro,[matrix[c,e] for c,e in PAIR_LABELS]]
            samples=distance_bootstrap(d,labels,wc)
            for metric,value,draws in zip(P2_METRICS,points,samples.T):
                summary.append(row(2,metric,value,draws,representation=representation,mode="raw",cohort="full_coad_cms",patients=370))
                boots[f"p2_{representation}_{metric}"]=draws
    npz(folder/"pathway.npz",hits=hits,counts=counts,chance=chance,collections=collections,pathway_names=names)
    npz(folder/"coad.npz",**distances,labels=labels,pooled_features=pooled)
    npz(folder/"bootstrap.npz",**boots);atomic_json(folder/"summary.json",summary);atomic_json(folder/"cancer_summary.json",cancer_summary)
    atomic_json(folder/"quality.json",quality)
    receipt(folder,["pathway.npz","coad.npz","bootstrap.npz","summary.json","cancer_summary.json","quality.json"],
            signature=signature,source=record,pan_patients=1056,coad_patients=370,equal_cancer_weighting=True,embedding_dim=dim)


def p3(adapter,record,folder,signature):
    if complete(folder):return
    prepared=EXT/"pan_cancer_probe3"
    x=np.load(prepared/"model_input.npy",mmap_mode="r");pathways=read_json(prepared/"pathways.json")
    slots,_,_=adapter.encode(x,pathways["visible_context"],batch_size=8)
    features=slots.astype(np.float64).mean(1)
    if features.shape!=(1056,record["embedding_dim"]):raise ValueError("Wrong native pooled width")
    with np.load(prepared/"targets.npz") as f:y=f["raw_ssgsea"]
    with threadpool_limits(limits=4):scores=fit_recovery(features,y,read_json(prepared/"splits.json"))
    if not np.isfinite(scores["r2"]).all():raise ValueError("Undefined pathway recovery")
    npz(folder/"scores.npz",features=features,**scores)
    summary=[row(3,"median_r2",np.median(scores["r2"]),cohort="balanced_pan_cancer",representation="pooled_pma",pathways=835)]
    atomic_json(folder/"summary.json",summary)
    write_csv(folder/"pathways.csv.gz",[dict(pathway=n,r2=float(r),alpha=float(a)) for n,r,a in zip(pathways["names"],scores["r2"],scores["alpha"])])
    receipt(folder,["scores.npz","summary.json","pathways.csv.gz"],signature=signature,source=record,pooled_pan_cancer_test_r2=True,
            prepared_sha256=sha256(prepared/"prepared.json"),embedding_dim=record["embedding_dim"])


def p4(adapter,record,folder,signature):
    if complete(folder):return
    prepared=EXT/"pan_cancer_probe4";protocol=read_json(prepared/"protocol.json")
    x=np.load(prepared/"model_input.npy",mmap_mode="r");patients=read_json(prepared/"patients.json")
    labels=np.array([p["cancer"] for p in patients]);energies=[];cancer_draws=[]
    for mask in protocol["masks"]:
        ia,ib=np.asarray(mask["A"]),np.asarray(mask["B"])
        a=adapter.encode(x,ia,batch_size=8)[0];b=adapter.encode(x,ib,batch_size=8,target=True)[0]
        matrices=native_matrix(adapter,a,b,x,ia,ib)
        own,same,other,cmeans=backgrounds(matrices["native"],labels,protocol["cancers"])
        energies.append(np.stack([own,same,other],axis=1));cancer_draws.append(cmeans)
        status(f"probes_{record['model_id']}_{record['step']}",phase="probe4",draw=mask["draw"])
    means=np.mean(energies,axis=0);per_cancer=[]
    for cancer in protocol["cancers"]:
        v=means[labels==cancer].mean(0)
        per_cancer.append(dict(cancer=cancer,patients=32,self_energy=float(v[0]),same_cancer_energy=float(v[1]),other_cancer_energy=float(v[2]),
                               patient_gap=float(v[1]-v[0]),cancer_gap=float(v[2]-v[1])))
    metrics=["self_energy","same_cancer_energy","other_cancer_energy","patient_gap","cancer_gap"]
    summary=[row(4,k,np.mean([c[k] for c in per_cancer]),cohort="balanced_pan_cancer",patients=1056,cancers=33) for k in metrics]
    npz(folder/"energies.npz",per_draw=np.asarray(energies),reference_cancer_means=np.asarray(cancer_draws),mean_energies=means)
    atomic_json(folder/"summary.json",summary);atomic_json(folder/"cancer_summary.json",per_cancer)
    receipt(folder,["energies.npz","summary.json","cancer_summary.json"],signature=signature,source=record,
            masks_sha256=sha256(prepared/"protocol.json"),all_selected_references=True,equal_cancer_weighting=True)


def run(model,step):
    verify_protocol();full_precision();folder=result_folder(model,step)
    if complete(folder):return
    adapter,record=load_model(model,step);before=adapter.fingerprint(full=True)
    signature=digest(dict(protocol=method_signature(),checkpoint=record["checkpoint_sha256"],embedding_dim=record["embedding_dim"]))
    start=time.monotonic()
    for name,function in [("p12",p12),("p3",p3),("p4",p4)]:
        status(f"probes_{model}_{step}",phase=name)
        function(adapter,record,folder/name,signature)
    if adapter.fingerprint(full=True)!=before:raise ValueError("Probing changed frozen model weights")
    receipt(folder,[f"{n}/done.json" for n in ["p12","p3","p4"]],source=record,signature=signature,
            model_fingerprint=before,elapsed_seconds=time.monotonic()-start)
    status(f"probes_{model}_{step}",phase="complete",elapsed_seconds=time.monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=MODELS);p.add_argument("step",type=int);a=p.parse_args();run(a.model,a.step)
