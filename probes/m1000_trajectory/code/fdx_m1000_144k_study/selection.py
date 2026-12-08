"""Selection and patience are independent of the decision to continue training."""
from __future__ import annotations

from copy import deepcopy
import math


def initial_selection(history, steps_per_epoch=720, patience_epochs=20, min_delta=0.0):
    if not history or steps_per_epoch < 1 or patience_epochs < 1 or min_delta < 0:
        raise ValueError("Invalid selection inputs")
    steps = [row["step"] for row in history]
    losses = [float(row["validation"]["loss"]) for row in history]
    if steps != sorted(set(steps)) or not all(math.isfinite(v) for v in losses):
        raise ValueError("Validation history must be ordered, unique and finite")
    best_index = min(range(len(history)), key=lambda i: losses[i])
    best_step = steps[best_index]
    return dict(best_step=best_step, best_loss=losses[best_index], last_improvement_step=best_step,
                last_validation_step=steps[-1], steps_per_epoch=steps_per_epoch,
                patience_epochs=patience_epochs, patience_steps=steps_per_epoch * patience_epochs,
                min_delta=min_delta, no_improvement_steps=steps[-1] - best_step,
                plateau_active=False, first_plateau_step=None, plateau_events=[], early_stopping=False)


def observe(state, step, loss):
    loss = float(loss)
    if step <= state["last_validation_step"] or not math.isfinite(loss):
        raise ValueError("Validation step must advance and loss must be finite")
    value = deepcopy(state)
    improved = loss < value["best_loss"] - value["min_delta"]
    if improved:
        value.update(best_step=step, best_loss=loss, last_improvement_step=step,
                     no_improvement_steps=0, plateau_active=False)
    else:
        value["no_improvement_steps"] = step - value["last_improvement_step"]
        if value["no_improvement_steps"] >= value["patience_steps"] and not value["plateau_active"]:
            value["plateau_active"] = True
            value["plateau_events"].append(dict(step=step, best_step=value["best_step"],
                                                best_loss=value["best_loss"], observed_loss=loss))
            if value["first_plateau_step"] is None:
                value["first_plateau_step"] = step
    value["last_validation_step"] = step
    return value, improved
