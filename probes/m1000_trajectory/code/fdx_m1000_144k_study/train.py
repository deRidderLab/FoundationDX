"""Exact-state continuation; validation patience is a marker, never a stop rule."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import signal
import time

from .common import *
from .selection import initial_selection, observe


class Continuation:
    """The production loop also accepts small synthetic inputs for restart tests."""

    def __init__(self, saved, cfg, settings, output, signature, train, val, device, origin):
        if settings["early_stopping"] or settings["mode"] != "min" or settings["min_delta"] != 0:
            raise ValueError("This protocol requires minimum loss, zero min_delta and no early stopping")
        self.cfg, self.settings, self.output, self.signature = cfg, settings, Path(output), signature
        self.train, self.val, self.origin = train, val, origin
        self.output.mkdir(parents=True, exist_ok=True)
        self.model, self.optimizer, self.order, self.masks = build(cfg, saved, device)
        self.step = saved["step"]
        self.history = deepcopy(saved["axis_history"])
        self.last = saved.get("last_training_metrics")
        self.selection = deepcopy(saved.get("selection_state"))
        self.elapsed_before = saved.get("active_training_seconds", 0.0)
        self.started = time.monotonic()
        self.baseline_needed = self.selection is None
        if not self.baseline_needed:
            expected = initial_selection(self.history, settings["steps_per_epoch"], settings["patience_epochs"])
            if (self.selection["best_step"] != expected["best_step"]
                    or self.selection["best_loss"] != expected["best_loss"]
                    or self.selection["last_validation_step"] != self.history[-1]["step"]
                    or self.history[-1]["step"] > self.step):
                raise ValueError("Resumed selection state disagrees with validation history")

    def elapsed(self):
        return self.elapsed_before + time.monotonic() - self.started

    def payload(self):
        return dict(format="m1000_144k_continuation_v1", arm="M1000", seed=self.cfg["seed"], step=self.step,
                    continuation_signature=self.signature, source_portable_signature=PARENT_SIGNATURE,
                    model_config=self.cfg["model_config"], arm_config=self.cfg["arm_config"],
                    loss_config=self.cfg["loss"], training_config=self.cfg["training"],
                    model_state_dict=self.model.backbone.state_dict(), training_state_dict=self.model.state_dict(),
                    optimizer_state_dict=self.optimizer.state_dict(), recovery_state=recover(self.order, self.masks),
                    axis_history=self.history, selection_state=self.selection, last_training_metrics=self.last,
                    mask_statistics=self.masks.summary(), parent=self.origin,
                    active_training_seconds=self.elapsed(), monitor_settings=self.settings)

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

    def publish_best(self):
        path = self.numbered(self.selection["best_step"])
        receipt = read_json(path.with_suffix(".json"))
        checked(path, receipt["sha256"])
        if receipt["signature"] != self.signature:
            raise ValueError("Selected checkpoint has a different identity")
        # Immutable numbered generations keep selection recoverable after a crash.
        # The convenient best.pt name is a hard link, so it uses no extra storage.
        link = self.output / f".best.{os.getpid()}.tmp"
        link.unlink(missing_ok=True)
        os.link(path, link)
        os.replace(link, self.output / "best.pt")
        atomic_json(self.output / "best.json", receipt)
        atomic_json(self.output / "best_checkpoint.json", dict(
            **receipt, checkpoint=str(path), best_link=str(self.output / "best.pt"),
            validation_loss=self.selection["best_loss"], epoch=self.selection["best_step"] / self.settings["steps_per_epoch"],
            monitor="combined validation loss", mode="min", min_delta=0.0,
            selection="lowest deterministic full-validation loss among evaluated checkpoints; earlier wins ties"))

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

    def begin(self):
        if self.baseline_needed:
            before = recover(self.order, self.masks)
            metrics = validate(self.model, self.val, self.cfg)
            if not equal_state(before, recover(self.order, self.masks)):
                raise AssertionError("Baseline validation changed training random/mask/order state")
            expected = self.history[-1]
            if expected["step"] != self.step:
                raise ValueError("Source history does not contain its final checkpoint")
            for key, value in expected["validation"].items():
                if not np.isclose(metrics[key], value, rtol=1e-6, atol=1e-7):
                    raise ValueError(f"Baseline validation differs from source: {key}: {metrics[key]} vs {value}")
            atomic_json(self.output / "baseline_validation.json", dict(
                passed=True, step=self.step, signature=self.signature, expected=expected["validation"],
                measured=metrics, training_rng_preserved=True, relative_tolerance=1e-6, absolute_tolerance=1e-7))
            self.history[-1]["validation"] = metrics
            self.selection = initial_selection(self.history, self.settings["steps_per_epoch"], self.settings["patience_epochs"])
            self.baseline_needed = False
            self.snapshot()
            print(dict(phase="baseline_verified", step=self.step, validation=metrics), flush=True)
        self.publish_best()
        self.persist()

    def validate_step(self):
        before = recover(self.order, self.masks)
        metrics = validate(self.model, self.val, self.cfg)
        if not equal_state(before, recover(self.order, self.masks)):
            raise AssertionError("Validation changed training random/mask/order state")
        self.selection, improved = observe(self.selection, self.step, metrics["loss"])
        self.history.append(dict(step=self.step, validation=metrics, train_last=self.last))
        if improved or self.step % self.settings["checkpoint_every"] == 0 or self.step == self.settings["target_steps"]:
            self.snapshot()
        if improved:
            self.publish_best()
        self.persist()
        print(dict(phase="validation", step=self.step, epoch=self.step / self.settings["steps_per_epoch"],
                   validation=metrics, best_step=self.selection["best_step"], best_loss=self.selection["best_loss"],
                   no_improvement_epochs=self.selection["no_improvement_steps"] / self.settings["steps_per_epoch"],
                   plateau_active=self.selection["plateau_active"], early_stopping=False), flush=True)

    def run(self, until=None, stop_requested=lambda: False, max_seconds=None):
        target = self.settings["target_steps"]
        until = target if until is None else until
        if not self.step <= until <= target:
            raise ValueError("Run target must be between the recovered step and absolute target")
        self.begin()
        while self.step < until:
            self.last = step_batch(self.model, self.optimizer, self.train[self.order.next()], self.masks)
            self.step += 1
            validated = self.step % self.settings["validation_every"] == 0 or self.step == target
            if validated:
                self.validate_step()
            elif self.step % self.settings["checkpoint_every"] == 0:
                self.snapshot()
            if self.step % 100 == 0:
                self.progress()
                print(dict(phase="training", step=self.step, **self.last), flush=True)
            if not validated and self.step % self.settings["recovery_every"] == 0:
                self.persist()
            if self.step < target and (stop_requested() or (max_seconds is not None and time.monotonic() - self.started >= max_seconds)):
                self.persist("interrupted")
                print(dict(phase="yielded", step=self.step, target_steps=target), flush=True)
                return False
        if self.step == target:
            self.snapshot()
            self.publish_best()
            self.persist("complete")
            atomic_json(self.output / "done.json", dict(step=self.step, signature=self.signature,
                        best=read_json(self.output / "best_checkpoint.json"), early_stopping=False,
                        plateau_events=self.selection["plateau_events"], time=time.time()))
            print(dict(phase="complete", step=self.step, best_step=self.selection["best_step"],
                       best_validation_loss=self.selection["best_loss"]), flush=True)
            return True
        self.persist("interrupted")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", default="auto", help="auto, or a verified continuation checkpoint")
    parser.add_argument("--steps", type=int, default=SETTINGS["target_steps"], help="Absolute total target")
    parser.add_argument("--minutes", type=float, default=230, help="Yield before the allocation's wall time")
    args = parser.parse_args()
    if args.steps != SETTINGS["target_steps"] or args.minutes < 5:
        raise ValueError("The frozen target is 144,000; the time slice must allow at least five minutes")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This continuation preserves the original one-GPU recipe")
    protocol = verify_protocol()
    pilot = read_json(ROOT / "pilot/done.json")
    if not pilot["passed"] or pilot["signature"] != protocol["signature"]:
        raise RuntimeError("The current protocol requires a successful GPU preflight")
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = config()
        train, val = load_data(cfg)
        if args.resume == "auto":
            saved, receipt = load_recovery(RUN / "recovery", protocol["signature"])
            if saved is None:
                saved = torch.load(PARENT, map_location="cpu", weights_only=False)
                verify_parent(saved, cfg)
                receipt = protocol["source_checkpoint"]
        else:
            saved, receipt = load_checkpoint(args.resume, protocol["signature"])
        if saved.get("continuation_signature"):
            if saved["monitor_settings"] != SETTINGS or saved["training_config"] != cfg["training"]:
                raise ValueError("Recovered training/monitor settings differ")
            for key, ck in [("model_config", "model_config"), ("arm_config", "arm_config"), ("loss_config", "loss")]:
                if saved[key] != cfg[ck]:
                    raise ValueError("Recovered model configuration differs")
        existing = RUN / "run.json"
        if existing.exists() and read_json(existing)["signature"] != protocol["signature"]:
            raise ValueError("Existing output has a different protocol")
        atomic_json(existing, dict(signature=protocol["signature"], config=cfg, settings=SETTINGS,
                    parent=protocol["source_checkpoint"], train_shape=list(train.shape), validation_shape=list(val.shape),
                    data_sha256=protocol["data_files"], torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), device="cuda"))
        atomic_json(RUN / "allocations" / f"{os.environ.get('SLURM_JOB_ID', str(os.getpid()))}.json",
                    dict(time=time.time(), resume=receipt, job_id=os.environ.get("SLURM_JOB_ID")))
        stopped = []
        for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGUSR1]:
            signal.signal(sig, lambda *_: stopped.append(True))
        session = Continuation(saved, cfg, SETTINGS, RUN, protocol["signature"], train, val, "cuda", protocol["source_checkpoint"])
        session.run(stop_requested=lambda: bool(stopped) or (ROOT / "jobs/STOP").exists(),
                    max_seconds=(args.minutes - 3) * 60)


if __name__ == "__main__":
    main()
