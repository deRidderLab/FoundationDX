"""Run the same four frozen numerical probes with isolated 576k output paths."""
from __future__ import annotations
import argparse
import time
from fdx_m1000_72k_study import probes as original
from .common import *

p12,p3,p4=[bind(getattr(original,n),status=status) for n in ["p12","p3","p4"]]


def run(step,pilot=False):
    verify_protocol();full_precision()
    folder=ROOT/"pilot/probes/step_072000" if pilot else result_folder(step)
    if step<=432000 and not pilot:
        if not probe_complete(step,verify=True):raise ValueError("Predecessor probe not complete")
        return folder
    adapter,record=load_model(step);signature=probe_signature(record);done=complete(folder)
    if done:
        if done["signature"]!=signature:raise ValueError("Existing probe signature differs")
        return folder
    before=adapter.fingerprint(full=True);started=time.monotonic()
    for phase,function in [("p12",p12),("p3",p3),("p4",p4)]:
        existing=complete(folder/phase)
        if existing and existing["signature"]!=signature:raise ValueError("Phase signature differs")
        status(f"probe_{step}",phase=phase);function(adapter,record,folder/phase,signature)
    if adapter.fingerprint(full=True)!=before:raise ValueError("Probing changed model weights")
    receipt(folder,[f"{n}/done.json" for n in ["p12","p3","p4"]],signature=signature,source=record,
            model_fingerprint=before,elapsed_seconds=time.monotonic()-started)
    status(f"probe_{step}",phase="complete");return folder


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step",type=int);a=p.parse_args();run(a.step)
