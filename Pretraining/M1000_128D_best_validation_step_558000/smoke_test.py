"""Verify package integrity and reference outputs without any patient data."""
from __future__ import annotations
import argparse
import csv
import json
import sys
import numpy as np
import pandas as pd
import torch
from downstream import ROOT,gene_names,iter_embeddings,load_model,normalization_statistics,normalize_expression,prepare_expression,verify_export


def expect_error(function):
    try:function()
    except (ValueError,TypeError):return
    raise AssertionError("Invalid expression input was accepted")


def main():
    p=argparse.ArgumentParser();p.add_argument("--device",default="cpu");a=p.parse_args()
    torch.set_num_threads(2);manifest=verify_export();model=load_model(device=a.device)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters())==4440833
    with np.load(ROOT/"reference/synthetic_check.npz",allow_pickle=False) as f:reference={k:f[k] for k in f.files}
    x=normalize_expression(reference["input_log1p"],input_scale="log1p")
    np.testing.assert_array_equal(x,reference["input_standardized"])
    frame=pd.DataFrame(reference["input_log1p"],columns=gene_names())
    shuffled=frame.iloc[:,np.random.default_rng(11).permutation(19205)]
    np.testing.assert_array_equal(prepare_expression(shuffled,input_scale="log1p"),x)
    with (ROOT/"metadata/genes.csv").open(newline="") as f:ids=[r["ensembl_gene_id"] for r in csv.DictReader(f)]
    ensembl=pd.DataFrame(reference["input_log1p"],columns=[name+".1" for name in ids])
    np.testing.assert_array_equal(prepare_expression(ensembl,input_scale="log1p",gene_format="ensembl"),x)
    expect_error(lambda:prepare_expression(frame.iloc[:,1:],input_scale="log1p"))
    invalid=reference["input_log1p"].copy();invalid[0,0]=np.nan
    expect_error(lambda:normalize_expression(invalid,input_scale="log1p"))
    expect_error(lambda:normalize_expression(-np.ones((1,19205),np.float32),input_scale="tpm"))
    tpm=np.full((1,19205),10,np.float32);mean,std=normalization_statistics()
    np.testing.assert_array_equal(normalize_expression(tpm,input_scale="tpm"),((np.log1p(tpm).astype(np.float64)-mean)/std).astype(np.float32))
    np.testing.assert_array_equal(normalize_expression(x,input_scale="standardized"),x)
    initial_grad_mode=torch.is_grad_enabled();generator=iter_embeddings(model,x,batch_size=2,return_tokens=True);batch=next(generator)
    assert torch.is_grad_enabled()==initial_grad_mode and not torch.is_inference_mode_enabled()
    assert batch["pooled"].shape==(2,128) and batch["tokens"].shape==(2,19205,128)
    outputs={"pooled":batch["pooled"],"tokens_selected":batch["tokens"][:,reference["gene_indices"]]}
    with torch.inference_mode():
        slots=torch.from_numpy(batch["pooled"]).to(a.device)[:,None,:]
        ids=torch.as_tensor(reference["gene_indices"],device=a.device)[None].expand(2,-1)
        outputs["projected"]=model.projector(slots).cpu().numpy()
        outputs["decoded_selected"]=model.decode(slots,ids,model.backbone).cpu().numpy()
    differences={}
    for name,value in outputs.items():
        np.testing.assert_allclose(value,reference[name],rtol=1e-5,atol=2e-5)
        differences[name]=float(np.max(np.abs(value-reference[name])))
    # A classifier trained after a yielded batch must still receive gradients.
    head=torch.nn.Linear(128,1);head(torch.from_numpy(batch["pooled"])).sum().backward()
    assert head.weight.grad is not None and all(p.grad is None for p in model.parameters())
    assert manifest["model_id"]=="M1000_128d" and manifest["step"]==558000
    print(json.dumps(dict(passed=True,model_id="M1000_128d",step=558000,embedding_dim=128,parameters=4440833,
                         genes=19205,pma_slots=1,device=a.device,maximum_reference_differences=differences,
                         checks=["file hashes","full checkpoint load","native PMA and contextual tokens","projector and decoder",
                                 "frozen normalization","shuffled gene columns","Ensembl version suffixes","invalid inputs",
                                 "no gradient-mode leakage into downstream heads"],
                         model_module_path=str(sys.modules["m1000.model"].__file__)),indent=2))


if __name__=="__main__":main()
