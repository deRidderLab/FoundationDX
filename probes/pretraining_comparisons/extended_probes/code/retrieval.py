"""Patient identity retrieval across fixed disjoint 1000-gene views."""
import time
import numpy as np
from sklearn.metrics import silhouette_samples
from .common import *
from .models import readouts


def unit(x):
    x=np.asarray(x,np.float64);n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or not np.isfinite(n).all() or (n<=1e-12).any():
        raise ValueError('Nonfinite or zero-norm representation')
    return x/n


def retrieval_statistics(a,b):
    a,b=unit(a),unit(b);n=len(a)
    if n<6: raise ValueError('Retrieval needs at least six unique patients')
    cross=1-np.clip(a@b.T,-1,1);same=np.diag(cross)
    all_stats=[]
    for d in [cross,cross.T]:
        order=np.argsort(d,axis=1,kind='stable')
        ranks=np.argmax(order==np.arange(n)[:,None],axis=1)+1
        all_stats.append(np.column_stack([ranks==1,ranks<=5,1/ranks]))
    direct=.5*(all_stats[0]+all_stats[1])
    within=.5*((1-np.clip(a@a.T,-1,1))+(1-np.clip(b@b.T,-1,1)))
    np.fill_diagonal(within,0)
    different_same_view=within.sum(1)/(n-1)
    cross_negative=.5*((cross.sum(1)-same)/(n-1)+(cross.sum(0)-same)/(n-1))
    joined=np.concatenate([a,b]);dist=1-np.clip(joined@joined.T,-1,1)
    dist=(dist+dist.T)*.5;np.fill_diagonal(dist,0)
    silhouettes=silhouette_samples(dist,np.tile(np.arange(n),2),metric='precomputed')
    sil=.5*(silhouettes[:n]+silhouettes[n:])
    metrics=['top1','top5','mrr','same_patient_distance','cross_view_margin','same_view_margin','silhouette']
    values=np.column_stack([direct,same,cross_negative-same,different_same_view-same,sil])
    assert np.isfinite(values).all()
    return metrics,values,bool(np.ptp(cross)<1e-12)


def extract(adapter):
    folder=HERE/'prepared';panel=read_json(folder/'done.json')
    signature=digest({'encoder':adapter.fingerprint(),'patients':panel['files']['model_input.npy'],
        'views':panel['files']['retrieval_views.json'],'method':method_identity(),'batch':8})
    output=HERE/'retrieval_features'/signature
    with locked(output/'extract.lock'):
        return _extract(adapter,folder,output,signature)


def _extract(adapter,folder,output,signature):
    if completed(output): return output
    output.mkdir(parents=True,exist_ok=True)
    x=np.load(folder/'model_input.npy',mmap_mode='r');views=read_json(folder/'retrieval_views.json')
    zs=[];means=[];started=time.monotonic()
    for v in views:
        z=[];t=[]
        for side in ['A','B']:
            a,b,_=adapter.encode(x,v[side]);z.append(a);t.append(b)
        zs.append(z);means.append(t)
        progress('retrieval_encoding',arm=adapter.record['arm'],step=adapter.record['step'],draw=v['draw'])
    atomic_npz(output/'features.npz',slots=np.asarray(zs),token_mean=np.asarray(means))
    receipt(output,['features.npz'],signature=signature,elapsed_seconds=time.monotonic()-started)
    return output


def analyze(feature_folder):
    feature_folder=Path(feature_folder);completed(feature_folder)
    output=HERE/'retrieval_analysis'/feature_folder.name
    with locked(output/'analysis.lock'):
        return _analyze(feature_folder,output)


def _analyze(feature_folder,output):
    if completed(output): return output
    output.mkdir(parents=True,exist_ok=True)
    patients=read_json(HERE/'prepared/patients.json');labels=np.array([r['cancer'] for r in patients])
    weights=np.load(HERE/'prepared/bootstrap.npz')
    with np.load(feature_folder/'features.npz') as f:
        slots=f['slots'];means=f['token_mean']
    summaries=[];patient_rows=[];quality=[]
    for c in COHORTS:
        ids=np.flatnonzero(labels==c);by_name={};degen={}
        for draw in range(5):
            aa=readouts(slots[draw,0,ids],means[draw,0,ids]);bb=readouts(slots[draw,1,ids],means[draw,1,ids])
            for name in aa:
                metrics,values,degenerate=retrieval_statistics(aa[name],bb[name])
                by_name.setdefault(name,[]).append(values);degen[name]=degen.get(name,False) or degenerate
        w=weights[c].astype(np.float64);denom=w.sum(1)
        for name,draws in by_name.items():
            values=np.mean(draws,axis=0);boot=(w@values)/denom[:,None]
            for j,metric in enumerate(metrics):
                lo,hi=np.quantile(boot[:,j],[.025,.975])
                summaries.append(dict(cohort=c,readout=name,metric=metric,n=len(ids),value=float(values[:,j].mean()),
                    lower=float(lo),upper=float(hi),chance=1/len(ids) if metric=='top1' else None,degenerate=degen[name]))
            for local,i in enumerate(ids):
                patient_rows.append(dict(cohort=c,patient=patients[i]['patient'],readout=name,
                    **dict(zip(metrics,map(float,values[local])))))
            quality.append(dict(cohort=c,readout=name,status='valid',degenerate=degen[name]))
    atomic_json(output/'summary.json',summaries);atomic_json(output/'quality.json',quality)
    write_csv(output/'patient_scores.csv.gz',patient_rows)
    receipt(output,['summary.json','quality.json','patient_scores.csv.gz'],feature_receipt_sha256=sha256(feature_folder/'done.json'))
    return output
