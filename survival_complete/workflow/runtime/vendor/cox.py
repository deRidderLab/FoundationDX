"""Complete-risk-set, event-normalized Breslow Cox objective.

Risk is log relative hazard: larger values predict earlier events.  At an event
time t, every patient with observed time >= t is in the risk set, including
censored patients at t.  Dataset strata retain separate risk sets.
"""
from __future__ import annotations

LOSS_ID = "breslow_event_mean_v1"


def normalize_survival_inputs(risk, time, event):
    import torch

    if not all(isinstance(value, torch.Tensor) for value in (risk, time, event)):
        raise TypeError("Cox inputs must be torch tensors")
    if risk.ndim == 2 and risk.shape[1] == 1:
        risk = risk[:, 0]
    if risk.ndim != 1 or time.ndim != 1 or event.ndim != 1:
        raise ValueError("Expected one risk, time, and event per patient; risk may be [N,1]")
    if not risk.numel() or not (risk.numel() == time.numel() == event.numel()):
        raise ValueError("Cox inputs must be nonempty and have identical lengths")
    if not torch.is_floating_point(risk):
        raise ValueError("Risk must have floating-point dtype")
    if not (risk.device == time.device == event.device):
        raise ValueError("Cox inputs must be on the same device")
    if not torch.isfinite(risk).all() or not torch.isfinite(time).all():
        raise ValueError("Cox risks and times must be finite")
    if not (time >= 0).all():
        raise ValueError("Cox times must be nonnegative; zero-time observations are retained")
    if not ((event == 0) | (event == 1)).all():
        raise ValueError("Event indicators must be binary (1=event, 0=censored)")
    if not (event == 1).any():
        raise ValueError("Each Cox risk set requires at least one event")
    return risk, time, event


def _pooled_breslow(risk, time, event):
    import torch

    order = torch.argsort(time, descending=True, stable=True)
    times = time[order]
    scores = risk[order]
    events = event[order].to(dtype=risk.dtype)
    _, counts = torch.unique_consecutive(times, return_counts=True)
    ends = torch.cumsum(counts, dim=0) - 1
    log_denominators = torch.repeat_interleave(torch.logcumsumexp(scores, dim=0)[ends], counts)
    loss = -((scores - log_denominators) * events).sum() / events.sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Breslow objective")
    return loss


def breslow_loss(risk, time, event, strata=None, *, aggregation="equal_mean"):
    """Return one scalar loss, with an equal mean across event-normalized strata.

    Risk accepts [N] or [N,1]; outcome vectors must be [N]. No minibatching,
    missing-stratum exclusion, or silent no-event fallback is performed.
    """
    import torch

    risk, time, event = normalize_survival_inputs(risk, time, event)
    if aggregation != "equal_mean":
        raise ValueError("Stratum aggregation must be 'equal_mean'")
    if strata is None:
        return _pooled_breslow(risk, time, event)
    raw_labels = list(strata)
    if len(raw_labels) != risk.numel():
        raise ValueError("Strata length differs from the number of patients")
    labels = []
    for value in raw_labels:
        if value is None or isinstance(value, (list, tuple, dict, set)):
            raise ValueError("Strata must contain scalar, nonmissing labels")
        if getattr(value, "ndim", 0) != 0:
            raise ValueError("Strata must be one-dimensional")
        label = str(value).strip()
        if label.lower() in {"", "nan", "none", "<na>", "nat"}:
            raise ValueError("Strata contain missing or empty labels")
        labels.append(label)
    losses = []
    for label in sorted(set(labels)):
        index = torch.tensor([i for i, value in enumerate(labels) if value == label],
                             dtype=torch.long, device=risk.device)
        values = normalize_survival_inputs(risk[index], time[index], event[index])
        losses.append(_pooled_breslow(*values))
    return torch.stack(losses).mean()
