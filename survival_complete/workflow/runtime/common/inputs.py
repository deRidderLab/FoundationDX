"""Outcome-free platform bridges and fold-specific ComBat correction."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .core import ROOT, DATA, config, atomic_json, read_json, digest, complete, is_complete, verify_input
from .adapter import genes


def pseudo_tpm_log(values, batches, microarray, reference):
    """Average-tie ranks within the declared partition; missing genes stay missing."""
    result=np.array(values,dtype=np.float32,copy=True)
    batches=np.asarray(batches);microarray=np.asarray(microarray,bool)
    for batch in sorted(set(batches[microarray])):
        rows=np.flatnonzero((batches==batch)&microarray)
        for col in range(values.shape[1]):
            valid=rows[np.isfinite(values[rows,col])]
            if not len(valid):continue
            q=rankdata(values[valid,col],method='average')/len(valid)
            pos=q*(len(reference)-1);lo=np.floor(pos).astype(int);hi=np.ceil(pos).astype(int)
            a=reference[lo,col].astype(np.float64);b=reference[hi,col].astype(np.float64)
            result[valid,col]=np.log1p(a+(b-a)*(pos-lo)).astype(np.float32)
    return result


def combat(values, registry, directory, arm, gene_order=None):
    gene_order = genes() if gene_order is None else list(gene_order)
    """ComBat receives only expression and batch IDs, never outcomes."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    batches=registry[['sample_id','dataset_id']].copy()
    if set(batches.columns)!={'sample_id','dataset_id'} or batches.sample_id.duplicated().any():raise ValueError('Invalid batch registry')
    counts=batches.dataset_id.value_counts()
    if len(counts)<2:
        audit={'arm':arm,'status':'not_applicable_single_training_batch','outcomes_used':False,
               'n_batches':int(len(counts)),'sample_ids':batches.sample_id.tolist()}
        atomic_json(directory/'audit.json',audit)
        return np.array(values,copy=True),audit
    if counts.min()<2:raise ValueError('ComBat batch has fewer than two expression samples')
    from .core import sha256
    identity=digest({'arm':arm,'ids':batches.to_dict('list'),'genes':gene_order,'input':__import__('hashlib').sha256(np.asarray(values,np.float32).tobytes()).hexdigest(),
                     'script':sha256(ROOT/'scripts/run_sva_combat.R')})
    if is_complete(directory,identity):
        return np.load(directory/'corrected.npy'),read_json(directory/'audit.json')
    frame=pd.DataFrame(values,columns=gene_order);frame.insert(0,'sample_id',batches.sample_id.to_numpy())
    frame.to_csv(directory/'expression.csv',index=False);batches.to_csv(directory/'batches.csv',index=False)
    cmd=[config()['rscript'],str(ROOT/'scripts/run_sva_combat.R'),'--expression',str(directory/'expression.csv'),
         '--batches',str(directory/'batches.csv'),'--output-dir',str(directory),'--required-sva-version',config()['sva_version'],
         '--arm',arm,'--heldout-expression-included','true' if arm=='combat_transductive' else 'false']
    with (directory/'R.out').open('w') as out,(directory/'R.err').open('w') as err:
        subprocess.run(cmd,check=True,stdout=out,stderr=err)
    corrected=pd.read_csv(directory/'expression_combat.csv.gz').set_index('sample_id')
    if corrected.index.astype(str).tolist()!=batches.sample_id.astype(str).tolist():raise ValueError('ComBat changed sample order')
    result=corrected[gene_order].to_numpy(np.float32)
    result[np.isnan(values)]=np.nan
    if np.isinf(result).any():raise ValueError('Infinite ComBat output')
    np.save(directory/'corrected.npy',result)
    audit={'arm':arm,'status':'corrected','n_batches':int(len(counts)),'sample_ids':batches.sample_id.tolist(),
           'outcomes_used':False,'heldout_expression_used':arm=='combat_transductive',
           'missing_mask_restored':True,'gene_schema':str(len(gene_order))+'_source_genes','r_manifest':read_json(directory/'combat_manifest.json')}
    atomic_json(directory/'audit.json',audit)
    complete(directory,identity,[directory/'corrected.npy',directory/'audit.json',directory/'batches.csv'])
    return result,audit


class FeatureProvider:
    def __init__(self, values, registry, job, encoder, directory, gene_order=None):
        self.genes = genes() if gene_order is None else list(gene_order)
        self.values=values;self.registry=registry.reset_index(drop=True);self.job=job
        self.encoder=encoder;self.directory=Path(directory)
        self.lookup={s:i for i,s in enumerate(self.registry.sample_id.astype(str))}
        self.reference=np.load(verify_input(DATA/'references/archs4/sorted_training_tpm.npy'),mmap_mode='r') if job['route']=='pseudo_tpm' else None
        self.static=None;self.static_audit=None

    def bridge(self,index):
        v=np.asarray(self.values[index],np.float32)
        r=self.registry.iloc[index].reset_index(drop=True)
        if self.reference is not None:
            v=pseudo_tpm_log(v,r.dataset_id.to_numpy(),r.microarray.to_numpy(),self.reference)
        return v,r

    def pair(self,train_ids,valid_ids,tag):
        ti=np.array([self.lookup[s] for s in train_ids]);vi=np.array([self.lookup[s] for s in valid_ids])
        if set(train_ids)&set(valid_ids):raise ValueError('Train/evaluation patient overlap')
        # Global outcome-blind transduction is explicit. Direct/no correction is also static.
        static=(self.job['correction']=='combat_transductive' or (self.job['correction']=='none' and self.reference is None))
        context={'route':self.job['route'],'correction':self.job['correction'],'reference_policy':config()['reference_policy'] if self.reference is not None else None,
                 'bridge_uses_evaluation_expression':self.reference is not None,'outcomes_used':False}
        if static:
            if self.static is None:
                values,registry=self.bridge(np.arange(len(self.registry)))
                if self.job['correction']=='combat_transductive':
                    values,audit=combat(values,registry,self.directory/'combat_global',self.job['correction'],self.genes)
                    context['combat_status']=audit['status']
                self.static=self.encoder.extract(values,registry.sample_id.tolist(),self.directory/'tokens_global',context)
                self.static_audit=dict(context)
            return ({k:np.asarray(v[ti]) for k,v in self.static.items()},
                    {k:np.asarray(v[vi]) for k,v in self.static.items()},dict(self.static_audit),[])
        train,rt=self.bridge(ti);valid,rv=self.bridge(vi)
        context['rank_scope']='separate_training_and_validation_partition_per_dataset'
        if self.job['correction']=='combat_train_only':
            train,audit=combat(train,rt,self.directory/tag/'combat_training',self.job['correction'],self.genes)
            context['combat_status']=audit['status']
        a=self.directory/tag/'tokens_train';b=self.directory/tag/'tokens_evaluate'
        return (self.encoder.extract(train,rt.sample_id.tolist(),a,{**context,'partition':'train'}),
                self.encoder.extract(valid,rv.sample_id.tolist(),b,{**context,'partition':'evaluate'}),context,[a,b])

    def cleanup(self,paths):
        if config()['keep_token_cache']:return
        import shutil
        for path in paths:
            path=Path(path).resolve();path.relative_to(self.directory.resolve())
            # Only explicitly regenerable token cache arrays; saved heads and audit data remain.
            for p in path.glob('*.npy'):p.unlink()
            marker=path/'complete.json'
            if marker.exists():marker.rename(path/'retired_cache_manifest.json')

    def evaluate_only(self, ids, tag):
        """Outcome-free scoring route for a head already frozen on native TCGA."""
        if self.job['branch'] != 'external' or self.job['correction'] != 'none':
            raise ValueError('Score-only extraction requires uncorrected external transfer')
        indices = np.asarray([self.lookup[s] for s in ids])
        values, registry = self.bridge(indices)
        directory = self.directory / tag / 'tokens_evaluate'
        audit = {'route': self.job['route'], 'correction': 'none', 'outcomes_used': False,
                 'rank_scope': 'per_external_dataset', 'frozen_TCGA_training_features_recomputed': False,
                 'bridge_uses_evaluation_expression': self.reference is not None}
        features = self.encoder.extract(values, registry.sample_id.tolist(), directory, audit)
        return {}, features, audit, [directory]

    def finish(self):
        self.static=None
        self.cleanup([self.directory/'tokens_global'])
