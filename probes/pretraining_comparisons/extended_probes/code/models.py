"""Full frozen models, with faithful biological pooling and active native heads."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .common import DATA, checked, digest, original_config, read_json, sha256


def construct(record, device='cpu', initial_seed=None):
    from ..models import AxisSSL, setup
    arm=record['arm']; seed=0 if initial_seed is None else initial_seed
    cfg=original_config(); definition=cfg['arms'][arm]
    if definition.get('slots',1) != 1:
        raise ValueError(f'Single-slot model required: {arm}')
    if definition.get('legacy'):
        if arm=='R':
            from fdx_attention_study.engine import build
        else:
            from fdx_pretraining_study.engine import build
        model,_=build(definition['legacy'],seed,device='cpu')
    else:
        setup(seed)
        model=AxisSSL(cfg['model_config'],definition,cfg['loss'],False)
    if initial_seed is None:
        checked(record['checkpoint'],record['checkpoint_sha256'])
        saved=torch.load(record['checkpoint'],map_location='cpu',weights_only=False)
        if saved['step']!=record['step'] or saved['seed']!=0: raise ValueError('Checkpoint identity differs')
        model.load_state_dict(saved['training_state_dict'],strict=True)
    model.to(device).eval().requires_grad_(False)
    return Adapter(model,record,initial_seed)


class Adapter:
    def __init__(self,model,record,initial_seed):
        self.model,self.record,self.initial_seed=model,record,initial_seed
        self.backbone=model.backbone
        self.device=next(model.parameters()).device
        self.slots=int(record['arm_config'].get('slots',1))
        self.loss=('expression' if record['arm']=='R'
                   else original_config()['arms'][record['arm']]['loss'])
        self.alignment=original_config()['arms'].get(record['arm'],{}).get('alignment','centroid')

    def fingerprint(self, full=False):
        h=hashlib.sha256()
        state=self.model.state_dict() if full else self.backbone.state_dict()
        for name,value in sorted(state.items()):
            h.update(name.encode());h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        if full:
            h.update(digest({'class':type(self.model).__module__+'.'+type(self.model).__name__,
                'loss':self.loss,'alignment':self.alignment,'weights':getattr(self.model,'loss_config',{})}).encode())
        return h.hexdigest()

    def pool(self,tokens,ids,backbone=None):
        b=backbone or self.backbone
        return b.global_encoder.pma(tokens)

    @torch.inference_mode()
    def encode(self,x,ids,batch_size=8,subset_mean=None,target=False):
        b=getattr(self.model,'target_backbone',None) if target else self.backbone
        b=b if b is not None else self.backbone
        ids=torch.as_tensor(ids,dtype=torch.long,device=self.device)
        slots=[];means=[];subsets=[]
        sm=None if subset_mean is None else torch.as_tensor(subset_mean,dtype=torch.float32,device=self.device)
        for start in range(0,len(x),batch_size):
            values=torch.as_tensor(np.array(x[start:start+batch_size],copy=True),device=self.device,dtype=torch.float32)
            tokens=b.encode_tokens(values[:,ids],ids)
            z=self.pool(tokens,ids,b)
            if not torch.isfinite(tokens).all() or not torch.isfinite(z).all(): raise ValueError('Nonfinite encoder output')
            slots.append(z.cpu().numpy());means.append(tokens.mean(1).cpu().numpy())
            if sm is not None:
                # Same FP32 reduction / FP16 subset storage as the colleague's adapter.
                subsets.append(torch.einsum('bgd,gs->bsd',tokens,sm).half().cpu().numpy())
        return np.concatenate(slots),np.concatenate(means),(np.concatenate(subsets) if subsets else None)

    def decode(self,z,ids,backbone):
        if hasattr(self.model,'query_attention') and hasattr(self.model.backbone,'encode_slots'):
            return self.model.decode(z,ids,backbone)
        return self.model.decode(z[:,0],ids)

    @torch.inference_mode()
    def energy(self,slots_a,slots_b,x_a,x_b,ids_a,ids_b,batch_size=8):
        m=self.model;results=[]
        ia=torch.as_tensor(ids_a,device=self.device,dtype=torch.long)
        ib=torch.as_tensor(ids_b,device=self.device,dtype=torch.long)
        other=getattr(m,'target_backbone',None)
        other=other if other is not None else self.backbone
        weights=getattr(m,'loss_config',dict(pooled_weight=0.,auxiliary_weight=1.))
        for begin in range(0,len(slots_a),batch_size):
            end=begin+batch_size
            a=torch.as_tensor(slots_a[begin:end],device=self.device)
            b=torch.as_tensor(slots_b[begin:end],device=self.device)
            n=len(a); ia_b=ia[None].expand(n,-1);ib_b=ib[None].expand(n,-1)
            reconstruction=torch.zeros(n,device=self.device);alignment=reconstruction.clone()
            if self.loss!='jepa':
                ya=torch.as_tensor(np.array(x_a[begin:end][:,ids_a],copy=True),device=self.device)
                yb=torch.as_tensor(np.array(x_b[begin:end][:,ids_b],copy=True),device=self.device)
                reconstruction=.5*((self.decode(a,ib_b,self.backbone)-yb).square().mean(1)
                                    +(self.decode(b,ia_b,other)-ya).square().mean(1))
            if self.loss!='expression':
                if self.alignment=='centroid':
                    alignment=.25*(m.projector(a)-m.projector(b)).square().mean((1,2))
                else:
                    alignment=(m.predictor(a)-b).square().mean((1,2))
            total=float(weights['auxiliary_weight'])*reconstruction+float(weights['pooled_weight'])*alignment
            results.append(torch.stack([total,reconstruction,alignment],dim=1).double().cpu().numpy())
        return np.concatenate(results)


def readouts(slots,token_mean=None):
    x=np.asarray(slots,np.float64)
    result={'mean64':x.mean(1)}
    if token_mean is not None: result['token_mean']=np.asarray(token_mean,np.float64)
    if x.ndim != 3 or x.shape[1:] != (1, 64):
        raise ValueError(f'Unexpected single-slot array shape: {x.shape}')
    return result
