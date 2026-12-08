"""Deterministic fingerprints of nested checkpoint state."""
import hashlib
import numpy as np
import torch
def fingerprint(value):
    h=hashlib.sha256()
    def visit(v):
        h.update(type(v).__name__.encode()+b":")
        if isinstance(v,torch.Tensor):
            h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,np.ndarray):
            h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=lambda x:(type(x).__name__,repr(x))):visit(k);visit(v[k])
        elif isinstance(v,(tuple,list)):
            for x in v:visit(x)
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()
