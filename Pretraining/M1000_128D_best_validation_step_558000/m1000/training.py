"""Portable copies of the validated continuation/update helpers."""
from pathlib import Path
from copy import deepcopy
import csv
import errno
import os
import shutil
import time
import numpy as np
import torch
from m1000.io import atomic_json,atomic_torch,digest,read_json,sha256
from m1000.model import AxisSSL,setup
from m1000.order import BatchOrder
from m1000.masks import MultiMasks
from m1000.update import recover,restore,set_config,step_batch,equal_state
def _link_or_copy(source,target):
    try:os.link(source,target)
    except OSError as error:
        if error.errno!=errno.EXDEV:raise
        shutil.copyfile(source,target)


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return Path(path)


def check_optimizer(state, cfg):
    for group in state["param_groups"]:
        if (group["lr"] != cfg["training"]["lr"] or group["weight_decay"] != cfg["training"]["weight_decay"]
                or tuple(group["betas"]) != (0.9, 0.999) or group["eps"] != 1e-8 or group.get("maximize", False)):
            raise ValueError("Optimizer hyperparameters differ from the trained recipe")


def build(cfg, saved, device):
    setup(cfg["seed"])
    set_config(cfg)
    model = AxisSSL(cfg["model_config"], cfg["arm_config"], cfg["loss"],
                    cfg["training"]["activation_checkpointing"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"],
                                 weight_decay=cfg["training"]["weight_decay"])
    order = BatchOrder(saved["recovery_state"]["order"]["count"], cfg["training"]["batch_size"], cfg["seed"])
    masks = MultiMasks(cfg["model_config"]["n_genes"], cfg["arm_config"], cfg["seed"])
    model.load_state_dict(saved["training_state_dict"], strict=True)
    # AdamW's CPU step counters (and CPU moment tensors in CPU tests) can be
    # aliased by load_state_dict. A restored live optimizer must not modify the
    # in-memory checkpoint used to construct an independent comparison branch.
    optimizer.load_state_dict(deepcopy(saved["optimizer_state_dict"]))
    check_optimizer(optimizer.state_dict(), cfg)
    restore(saved["recovery_state"], order, masks)
    return model, optimizer, order, masks


def save_checkpoint(path, payload, signature):
    """Publish a checkpoint followed by its checksum receipt."""
    path = Path(path)
    atomic_torch(path, payload)
    atomic_json(path.with_suffix(".json"), dict(step=payload["step"], sha256=sha256(path), signature=signature))


def load_checkpoint(path, signature=None):
    path = Path(path)
    receipt = read_json(path.with_suffix(".json"))
    checked(path, receipt["sha256"])
    if signature is not None and receipt["signature"] != signature:
        raise ValueError("Checkpoint receipt belongs to a different continuation")
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value["step"] != receipt["step"]:
        raise ValueError("Checkpoint and receipt disagree on step")
    if signature is not None and value.get("continuation_signature") != signature:
        raise ValueError("Checkpoint payload belongs to a different continuation")
    return value, receipt


def save_recovery(folder, payload, signature):
    """Keep a verified previous generation if latest publication is interrupted."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pt"
    if latest.exists() and latest.with_suffix(".json").exists():
        try:
            receipt = read_json(latest.with_suffix(".json"))
            checked(latest, receipt["sha256"])
        except (ValueError, OSError):
            # Do not replace the valid backup with an incomplete latest generation.
            load_checkpoint(folder / "previous.pt", signature)
        else:
            link = folder / f".previous.{os.getpid()}.tmp"
            link.unlink(missing_ok=True)
            os.link(latest, link)
            os.replace(link, folder / "previous.pt")
            atomic_json(folder / "previous.json", receipt)
    save_checkpoint(latest, payload, signature)


def load_recovery(folder, signature):
    errors = []
    for name in ["latest", "previous"]:
        path = Path(folder) / f"{name}.pt"
        receipt = path.with_suffix(".json")
        if not path.exists() and not receipt.exists():
            continue
        if not path.exists() or not receipt.exists():
            errors.append(f"{name}: incomplete checkpoint/receipt pair")
            continue
        try:
            value, receipt = load_checkpoint(path, signature)
            return value, dict(path=str(path), **receipt)
        except (ValueError, OSError, RuntimeError, EOFError) as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise RuntimeError("No verified recovery state: " + "; ".join(errors))
    return None, None


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def validate(model,values,cfg):
    device=next(model.parameters()).device;was_training=model.training
    result={};count=0;batch_size=cfg["training"]["batch_size"]
    model.eval()
    try:
        devices=[device.index or 0] if device.type=="cuda" else []
        with torch.random.fork_rng(devices=devices),torch.no_grad():
            torch.manual_seed(17);masks=MultiMasks(values.shape[1],cfg["arm_config"],17)
            for begin in range(0,len(values),batch_size):
                x=torch.as_tensor(np.array(values[begin:begin+batch_size],copy=True),device=device)
                c,t=[torch.as_tensor(v,device=device) for v in masks.sample(len(x),count=False)]
                loss,terms,_=model(x,c,t)
                for key,value in dict(loss=loss,**terms).items():
                    if not torch.isfinite(value):raise ValueError("Nonfinite validation score")
                    result[key]=result.get(key,0.)+float(value)*len(x)
                count+=len(x)
    finally:model.train(was_training)
    if count==0:raise ValueError("Validation data is empty")
    return {k:v/count for k,v in result.items()}|dict(samples=count)


def minimum(history):
    steps = [r["step"] for r in history]
    losses = [float(r["validation"]["loss"]) for r in history]
    if not steps or steps != sorted(set(steps)) or not np.isfinite(losses).all():
        raise ValueError("Validation history must be ordered, unique and finite")
    best = min(history,key=lambda r:r["validation"]["loss"])
    return dict(best_step=best["step"],best_loss=float(best["validation"]["loss"]),last_validation_step=steps[-1])


class PreviousLoop:
    def elapsed(self):
        return self.elapsed_before + time.monotonic() - self.started

    def numbered(self, step=None):
        return self.output / "checkpoints" / f"step_{self.step if step is None else step:06d}.pt"

    def snapshot(self):
        path = self.numbered()
        payload = self.payload()
        if path.exists() and path.with_suffix(".json").exists():
            old, _ = load_checkpoint(path, self.signature)
            for key in ["training_state_dict", "optimizer_state_dict", "recovery_state", "selection_state"]:
                if not equal_state(old[key], payload[key]):
                    raise ValueError(f"Existing checkpoint differs at {self.step}: {key}")
        else:
            save_checkpoint(path, payload, self.signature)

    def write_history(self):
        atomic_json(self.output / "validation.json", dict(signature=self.signature, step=self.step,
                    selection=self.selection, history=self.history))
        rows = []
        for row in self.history:
            metrics = row["validation"]
            rows.append(dict(step=row["step"], epoch=row["step"] / self.settings["steps_per_epoch"],
                             phase="source" if row["step"] <= self.settings["start_step"] else "continuation",
                             validation_loss=metrics["loss"], reconstruction=metrics["auxiliary"],
                             alignment=metrics["alignment"], sigreg=metrics["sigreg"],
                             weighted_alignment=self.cfg["loss"]["pooled_weight"] * metrics["alignment"],
                             weighted_sigreg=self.cfg["loss"]["sigreg_weight"] * metrics["sigreg"],
                             validation_samples=metrics["samples"]))
        write_csv(self.output / "validation.csv", rows)

    def progress(self, phase="training"):
        elapsed = self.elapsed()
        advanced = self.step - self.settings["start_step"]
        eta = (self.settings["target_steps"] - self.step) * elapsed / advanced if advanced > 0 else None
        value = dict(step=self.step, target_steps=self.settings["target_steps"],
                     epoch=self.step / self.settings["steps_per_epoch"], phase=phase, time=time.time(),
                     signature=self.signature, metrics=self.last, selection=self.selection,
                     active_training_seconds=elapsed, estimated_remaining_active_seconds=eta,
                     job_id=os.environ.get("SLURM_JOB_ID"))
        atomic_json(self.output / "progress.json", value)
        return value

    def persist(self, phase="training"):
        save_recovery(self.output / "recovery", self.payload(), self.signature)
        self.write_history()
        self.progress(phase)


class Continuation:
    # These pinned operations depend only on the supplied instance and output
    # paths. Selection, initialization and the loop below have no patience state.
    elapsed = PreviousLoop.elapsed
    numbered = PreviousLoop.numbered
    snapshot = PreviousLoop.snapshot
    write_history = PreviousLoop.write_history
    progress = PreviousLoop.progress
    persist = PreviousLoop.persist

    def __init__(self,saved,c,settings,output,signature,train,val,device,origin):
        self.cfg,self.settings,self.output,self.signature = c,settings,Path(output),signature
        self.output.mkdir(parents=True,exist_ok=True)
        self.train,self.val,self.origin = train,val,deepcopy(origin)
        self.model,self.optimizer,self.order,self.masks = build(c,saved,device)
        self.step = saved["step"]
        self.history = deepcopy(saved["axis_history"])
        self.last = saved.get("last_training_metrics")
        self.fresh_source = saved.get("continuation_signature") != signature
        self.selection = minimum(self.history)
        if self.history[-1]["step"] > self.step:
            raise ValueError("Validation history extends beyond recovered weights")
        if self.fresh_source:
            if self.step != settings["start_step"]:
                raise ValueError("New continuation must start at its source checkpoint")
            self.elapsed_before = 0.0
        else:
            if saved["selection_state"] != self.selection or saved["monitor_settings"] != settings:
                raise ValueError("Recovered selection or settings differ")
            self.elapsed_before = saved.get("active_training_seconds",0.0)
        self.started = time.monotonic()
        self.source_portable_signature = saved.get("source_portable_signature",saved.get("portable_signature"))

    def payload(self):
        return dict(format="m1000_portable_continuation_v1",arm="M1000",seed=self.cfg["seed"],step=self.step,
                    continuation_signature=self.signature,source_portable_signature=self.source_portable_signature,
                    model_config=self.cfg["model_config"],arm_config=self.cfg["arm_config"],loss_config=self.cfg["loss"],
                    training_config=self.cfg["training"],model_state_dict=self.model.backbone.state_dict(),
                    training_state_dict=self.model.state_dict(),optimizer_state_dict=self.optimizer.state_dict(),
                    recovery_state=recover(self.order,self.masks),axis_history=self.history,selection_state=self.selection,
                    last_training_metrics=self.last,mask_statistics=self.masks.summary(),parent=self.origin,
                    active_training_seconds=self.elapsed(),monitor_settings=self.settings)

    def publish_best(self):
        step = self.selection["best_step"]
        if step < self.settings["start_step"]:
            inherited = self.origin["inherited_best"]
            if inherited["step"] != step:
                raise ValueError("Inherited selected checkpoint differs")
            path = checked(inherited["path"],inherited["sha256"])
            r = read_json(path.with_suffix(".json"))
            if r["signature"] != inherited["signature"]:
                raise ValueError("Inherited checkpoint protocol differs")
        else:
            path = self.numbered(step)
            r = read_json(path.with_suffix(".json"));checked(path,r["sha256"])
            if r["signature"] != self.signature:
                raise ValueError("Selected checkpoint protocol differs")
        link = self.output/f".best.{os.getpid()}.tmp"
        link.unlink(missing_ok=True);_link_or_copy(path,link);os.replace(link,self.output/"best.pt")
        atomic_json(self.output/"best.json",r)
        atomic_json(self.output/"best_checkpoint.json",dict(**r,run_signature=self.signature,checkpoint=str(path),
                    best_link=str(self.output/"best.pt"),validation_loss=self.selection["best_loss"],
                    epoch=step/self.settings["steps_per_epoch"],inherited=step<self.settings["start_step"],
                    selection="minimum full-validation combined loss; earlier checkpoint wins exact ties"))

    def begin(self):
        if self.fresh_source:
            before = recover(self.order,self.masks)
            metrics = validate(self.model,self.val,self.cfg)
            if not equal_state(before,recover(self.order,self.masks)):
                raise AssertionError("Validation changed training state")
            expected = self.history[-1]["validation"]
            if self.history[-1]["step"] != self.step:
                raise ValueError("Source validation is missing")
            for key,value in expected.items():
                np.testing.assert_allclose(metrics[key],value,rtol=1e-6,atol=1e-7,err_msg=key)
            atomic_json(self.output/"baseline_validation.json",dict(passed=True,signature=self.signature,
                        step=self.step,expected=expected,measured=metrics,training_state_preserved=True))
            self.fresh_source = False
            self.snapshot()
            print(dict(phase="baseline_verified",step=self.step,validation=metrics),flush=True)
        self.publish_best();self.persist()

    def validate_step(self):
        before = recover(self.order,self.masks)
        metrics = validate(self.model,self.val,self.cfg)
        if not equal_state(before,recover(self.order,self.masks)):
            raise AssertionError("Validation changed training state")
        improved = metrics["loss"] < self.selection["best_loss"]
        self.history.append(dict(step=self.step,validation=metrics,train_last=self.last))
        self.selection = minimum(self.history)
        if improved or self.step%self.settings["checkpoint_every"]==0 or self.step==self.settings["target_steps"]:
            self.snapshot()
        if improved:
            self.publish_best()
        self.persist()
        print(dict(phase="validation",step=self.step,epoch=self.step/self.settings["steps_per_epoch"],
                   validation=metrics,best_step=self.selection["best_step"],best_loss=self.selection["best_loss"]),flush=True)

    def run(self,until=None,stop_requested=lambda:False,max_seconds=None):
        target = self.settings["target_steps"];until = target if until is None else until
        if not self.step<=until<=target:
            raise ValueError("Invalid absolute target")
        self.begin()
        while self.step<until:
            self.last=step_batch(self.model,self.optimizer,self.train[self.order.next()],self.masks);self.step+=1
            evaluated=self.step%self.settings["validation_every"]==0 or self.step==target
            if evaluated:
                self.validate_step()
            elif self.step%self.settings["checkpoint_every"]==0:
                self.snapshot()
            if self.step%100==0:
                self.progress();print(dict(phase="training",step=self.step,**self.last),flush=True)
            if not evaluated and self.step%self.settings["recovery_every"]==0:
                self.persist()
            if self.step<target and (stop_requested() or (max_seconds is not None and time.monotonic()-self.started>=max_seconds)):
                self.persist("interrupted");return False
        if self.step==target:
            self.snapshot();self.publish_best();self.persist("complete")
            atomic_json(self.output/"done.json",dict(step=self.step,signature=self.signature,
                        best=read_json(self.output/"best_checkpoint.json"),time=time.time()))
            print(dict(phase="complete",step=self.step,best=self.selection),flush=True)
            return True
        self.persist("interrupted");return False


def load_data(folder,cfg):
    train=np.load(Path(folder)/"train.npy",mmap_mode="r",allow_pickle=False)
    val=np.load(Path(folder)/"val.npy",mmap_mode="r",allow_pickle=False)
    if train.shape!=(23064,19205) or val.shape!=(2563,19205) or train.dtype!=np.float32 or val.dtype!=np.float32:
        raise ValueError("Expected the original normalized FP32 pretraining arrays")
    return train,val
