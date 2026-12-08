from __future__ import annotations

import types
from fdx_m1000_432k_study.common import *
from fdx_m1000_432k_study import common as previous

ROOT=Path(__file__).resolve().parent
RUN=ROOT/"runs/M1000_128d"
REPORT=REPO/"reports/fdx_m1000_576k_2026-11-09"
PARENT_ROOT=previous.ROOT
PARENT_RUN=previous.RUN
PARENT=PARENT_RUN/"checkpoints/step_432000.pt"
PARENT_SIGNATURE=previous.protocol_signature()
FUTURE_STEPS=list(range(439200,576001,7200))
SETTINGS=dict(previous.SETTINGS,start_step=432000,target_steps=576000)


def bind(function,**replacements):
    namespace=dict(function.__globals__);namespace.update(replacements)
    return types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)


def cfg():return read_json(ROOT/"config.json")


def scientific_hashes():
    names=["common.py","prepare.py","train.py","pilot.py","probes.py","train.sbatch","pilot.sbatch","evaluate.sbatch"]
    return {str((ROOT/n).relative_to(REPO)):sha256(ROOT/n) for n in names}


def verify_plan(check_data=True):
    p=read_json(ROOT/"plan.json")
    if digest({k:v for k,v in p.items() if k!="signature"})!=p["signature"] or p["settings"]!=SETTINGS:
        raise ValueError("576k plan changed")
    if p["parent_protocol"]!=previous.protocol_signature():raise ValueError("Predecessor identity changed")
    for name,checksum in p["sources"].items():checked(REPO/name,checksum)
    for name,checksum in p["inputs"].items():
        if check_data or not name.endswith(".npy"):checked(REPO/name,checksum)
    checked(ROOT/"prepared/initial_tests.json",p["tests_sha256"])
    return p


def parent_ready():
    path=PARENT_RUN/"done.json"
    if not path.exists():return False
    d=read_json(path)
    if d["signature"]!=PARENT_SIGNATURE or d["step"]!=432000:
        raise ValueError("Predecessor completion differs")
    return True


def parent_record():
    p=read_json(ROOT/"prepared/parent.json")
    if digest({k:v for k,v in p.items() if k!="manifest_signature"})!=p["manifest_signature"]:
        raise ValueError("Parent manifest changed")
    return {k:v for k,v in p.items() if k!="manifest_signature"}


def verify_protocol(check_data=True):
    plan=verify_plan(check_data)
    p=read_json(ROOT/"protocol.json")
    if digest({k:v for k,v in p.items() if k!="signature"})!=p["signature"] or p["plan_signature"]!=plan["signature"] or p["parent"]!=parent_record():
        raise ValueError("Launch protocol changed")
    for record in [p["parent"],p["parent"]["inherited_best"]]:checked(record["path"],record["sha256"])
    return p


def protocol_signature():return read_json(ROOT/"protocol.json")["signature"]


def status(name,**values):
    import time
    value=dict(time=time.time(),job=os.environ.get("SLURM_JOB_ID"),**values)
    atomic_json(ROOT/"status"/f"{name}.json",value);print(dict(worker=name,**value),flush=True)


def planned_steps():
    steps=set(previous.planned_steps()+FUTURE_STEPS)
    if (RUN/"done.json").exists():
        d=read_json(RUN/"done.json")
        if d["signature"]!=protocol_signature() or d["step"]!=576000:raise ValueError("Completion identity differs")
        steps.add(d["best"]["step"])
    return sorted(steps)


def source_checkpoint(step):
    if step<=432000:return previous.source_checkpoint(step)
    path=RUN/"checkpoints"/f"step_{step:06d}.pt"
    if not path.exists() or not path.with_suffix(".json").exists():return None
    r=read_json(path.with_suffix(".json"));c=cfg()
    if r["step"]!=step or r["signature"]!=protocol_signature():raise ValueError("Checkpoint receipt differs")
    return dict(model_id=MODEL,embedding_dim=128,arm="M1000",step=step,seed=0,checkpoint=str(path),
                checkpoint_sha256=r["sha256"],source_signature=r["signature"],source_format="m1000_576k_continuation_v1",
                model_config=c["model_config"],arm_config=c["arm_config"],loss_config=c["loss"])


def load_model(step,device="cuda"):
    if step<=432000:return previous.load_model(step,device)
    record=source_checkpoint(step)
    if record is None:raise FileNotFoundError(step)
    saved,_=load_checkpoint(record["checkpoint"],record["source_signature"]);c=cfg()
    previous.validate_saved(saved,c,step)
    if saved["format"]!=record["source_format"]:raise ValueError("Checkpoint format differs")
    setup(0);model=AxisSSL(c["model_config"],c["arm_config"],c["loss"],False)
    model.load_state_dict(saved["training_state_dict"],strict=True);model.to(device).eval().requires_grad_(False)
    from fdx_axis_study.extended_probes.models import Adapter
    return Adapter(model,record,None),record


def result_folder(step):
    return previous.result_folder(step) if step<=432000 else ROOT/"probes/M1000_128d"/f"step_{step:06d}"


def probe_signature(record):return digest(dict(protocol=protocol_signature(),checkpoint=record["checkpoint_sha256"],embedding_dim=128))


def probe_complete(step,verify=False):
    if step<=432000:return previous.probe_complete(step,verify)
    value=complete(result_folder(step),verify=verify)
    if value is None:return False
    record=source_checkpoint(step)
    if value["signature"]!=probe_signature(record) or value["source"]["checkpoint_sha256"]!=record["checkpoint_sha256"]:
        raise ValueError("Probe identity differs")
    if verify:
        for phase in ["p12","p3","p4"]:
            if complete(result_folder(step)/phase) is None:raise ValueError("Incomplete probe phase")
    return True
