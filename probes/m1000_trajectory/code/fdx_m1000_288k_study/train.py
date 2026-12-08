"""Continue from 144k with regular checkpoints and minimum-loss selection only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import signal
import time
from fdx_m1000_144k_study.train import Continuation as PreviousLoop
from .common import *


def minimum(history):
    steps = [r["step"] for r in history]
    losses = [float(r["validation"]["loss"]) for r in history]
    if not steps or steps != sorted(set(steps)) or not np.isfinite(losses).all():
        raise ValueError("Validation history must be ordered, unique and finite")
    best = min(history,key=lambda r:r["validation"]["loss"])
    return dict(best_step=best["step"],best_loss=float(best["validation"]["loss"]),last_validation_step=steps[-1])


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
        return dict(format="m1000_288k_continuation_v1",arm="M1000",seed=self.cfg["seed"],step=self.step,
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
        link.unlink(missing_ok=True);os.link(path,link);os.replace(link,self.output/"best.pt")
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


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--minutes",type=float,default=230);a=p.parse_args()
    if a.minutes<5 or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Training requires one visible GPU and a valid time slice")
    protocol=verify_protocol()
    gate=read_json(ROOT/"pilot/train/done.json")
    if not gate["passed"] or gate["signature"]!=protocol["signature"]:
        raise RuntimeError("GPU training acceptance check has not passed")
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"training.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c=cfg();train,val=load_data(c)
        saved,source=load_recovery(RUN/"recovery",protocol["signature"])
        if saved is None:
            checked(PARENT,PARENT_SHA)
            saved=torch.load(PARENT,map_location="cpu",weights_only=False)
            if saved["continuation_signature"]!=PARENT_SIGNATURE:
                raise ValueError("Parent checkpoint protocol differs")
            source=parent_record()
        validate_saved(saved,c,saved["step"])
        if (RUN/"run.json").exists() and read_json(RUN/"run.json")["signature"]!=protocol["signature"]:
            raise ValueError("Existing output belongs to another run")
        atomic_json(RUN/"run.json",dict(signature=protocol["signature"],config=c,settings=SETTINGS,
                    parent=parent_record(),train_shape=list(train.shape),validation_shape=list(val.shape),
                    torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
        atomic_json(RUN/"allocations"/f"{os.environ.get('SLURM_JOB_ID',os.getpid())}.json",dict(source=source,time=time.time()))
        stop=[]
        for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGUSR1]:
            signal.signal(sig,lambda *_:stop.append(True))
        session=Continuation(saved,c,SETTINGS,RUN,protocol["signature"],train,val,"cuda",parent_record())
        session.run(stop_requested=lambda:bool(stop) or (ROOT/"jobs/STOP").exists(),max_seconds=(a.minutes-3)*60)


if __name__=="__main__":main()
