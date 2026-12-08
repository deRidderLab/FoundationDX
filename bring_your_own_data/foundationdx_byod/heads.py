"""Low-rank bilinear downstream heads, losses, metrics, and fitting helpers.

The frozen encoder is intentionally outside this module.  Functions here
consume gene-token arrays exactly as supplied and never fit token- or
rank-feature scalers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    precision_recall_curve,
)

from .utils import resolve_device, seed_everything


TASKS = {"binary", "multiclass", "regression", "survival"}


def _validate_task(task: str) -> str:
    task = str(task).strip().lower()
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {sorted(TASKS)}")
    return task


def _finite_vector(values: Sequence[Any], name: str, *, dtype: Any = float) -> np.ndarray:
    array = np.asarray(values, dtype=dtype).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a non-empty finite vector")
    return array


def _integer_vector(values: Sequence[Any], name: str) -> np.ndarray:
    numeric = _finite_vector(values, name, dtype=float)
    rounded = np.rint(numeric)
    if not np.array_equal(numeric, rounded):
        raise ValueError(f"{name} must contain integer values")
    return rounded.astype(np.int64)


@dataclass
class MedianIQRTargetScaler:
    """Training-only robust target transform used for regression heads."""

    median: float | None = None
    iqr: float | None = None
    n_samples_seen: int = 0

    def fit(self, values: Sequence[float]) -> "MedianIQRTargetScaler":
        target = _finite_vector(values, "regression target")
        q25, median, q75 = np.quantile(target, [0.25, 0.5, 0.75])
        iqr = float(q75 - q25)
        if not np.isfinite(iqr) or iqr <= 0:
            raise ValueError("Regression training target has zero or non-finite IQR")
        self.median = float(median)
        self.iqr = iqr
        self.n_samples_seen = int(target.size)
        return self

    def _check_fitted(self) -> tuple[float, float]:
        if self.median is None or self.iqr is None or self.n_samples_seen < 1:
            raise RuntimeError("MedianIQRTargetScaler is not fitted")
        return float(self.median), float(self.iqr)

    def transform(self, values: Sequence[float]) -> np.ndarray:
        median, iqr = self._check_fitted()
        target = _finite_vector(values, "regression target")
        return ((target - median) / iqr).astype(np.float32)

    def inverse_transform(self, values: Sequence[float]) -> np.ndarray:
        median, iqr = self._check_fitted()
        scaled = _finite_vector(values, "scaled regression prediction")
        return (scaled * iqr + median).astype(float)

    def to_dict(self) -> dict[str, float | int | str]:
        median, iqr = self._check_fitted()
        return {
            "type": "training_only_median_iqr",
            "median": median,
            "iqr": iqr,
            "n_samples_seen": int(self.n_samples_seen),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MedianIQRTargetScaler":
        if payload.get("type") != "training_only_median_iqr":
            raise ValueError("Invalid regression target-scaler payload")
        scaler = cls(
            median=float(payload["median"]),
            iqr=float(payload["iqr"]),
            n_samples_seen=int(payload["n_samples_seen"]),
        )
        scaler._check_fitted()
        if scaler.iqr is None or scaler.iqr <= 0:
            raise ValueError("Regression target-scaler IQR must be positive")
        return scaler


class LowRankBilinearHead(nn.Module):
    """Shared low-rank bilinear readout for all supported downstream tasks."""

    def __init__(
        self,
        n_genes: int,
        token_dim: int,
        rank: int,
        task: str,
        *,
        n_classes: int | None = None,
    ) -> None:
        super().__init__()
        self.n_genes = int(n_genes)
        self.token_dim = int(token_dim)
        self.rank = int(rank)
        self.task = _validate_task(task)
        if min(self.n_genes, self.token_dim, self.rank) < 1:
            raise ValueError("n_genes, token_dim, and rank must be positive")
        if self.task == "multiclass":
            if n_classes is None or int(n_classes) < 2:
                raise ValueError("Multiclass heads require n_classes >= 2")
            self.n_classes = int(n_classes)
        else:
            if n_classes not in {None, 1}:
                raise ValueError(f"{self.task} heads do not accept n_classes={n_classes}")
            self.n_classes = 1

        self.U = nn.Parameter(torch.randn(self.n_genes, self.rank) * 0.01)
        self.V = nn.Parameter(torch.randn(self.token_dim, self.rank) * 0.01)
        # A Cox intercept is unidentifiable because it cancels from every risk
        # set.  Disabling it makes the saved survival state unambiguous.
        self.output = nn.Linear(
            self.rank,
            self.n_classes,
            bias=self.task != "survival",
        )

    def rank_features(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"Expected tokens with shape [batch, genes, dim], got {tuple(tokens.shape)}")
        if int(tokens.shape[1]) != self.n_genes or int(tokens.shape[2]) != self.token_dim:
            raise ValueError(
                f"Token shape {tuple(tokens.shape)} is incompatible with "
                f"n_genes={self.n_genes}, token_dim={self.token_dim}"
            )
        projected = torch.einsum("bgd,dr->bgr", tokens, self.V)
        return torch.einsum("bgr,gr->br", projected, self.U)

    def features(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compatibility name for the rank-feature representation."""

        return self.rank_features(tokens)

    @property
    def head(self) -> nn.Linear:
        """Task-specific output layer, exposed under the established name."""

        return self.output

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        output = self.output(self.rank_features(tokens))
        return output if self.task == "multiclass" else output.squeeze(-1)


def binary_pos_weight(target: Sequence[int]) -> float:
    values = _integer_vector(target, "binary target")
    if not set(values.tolist()).issubset({0, 1}):
        raise ValueError("Binary targets must contain only 0 and 1")
    positives = int(np.sum(values == 1))
    negatives = int(np.sum(values == 0))
    if positives < 1 or negatives < 1:
        raise ValueError("Binary training requires both classes")
    return float(negatives / positives)


def multiclass_weights(target: Sequence[int], n_classes: int) -> np.ndarray:
    values = _integer_vector(target, "multiclass target")
    n_classes = int(n_classes)
    if n_classes < 2 or np.any(values < 0) or np.any(values >= n_classes):
        raise ValueError("Multiclass targets must be integer indices in [0, n_classes)")
    counts = np.bincount(values, minlength=n_classes)
    if np.any(counts == 0):
        raise ValueError("Every configured class must occur in the training split")
    return (len(values) / (n_classes * counts.astype(float))).astype(np.float32)


def binary_loss(logits: torch.Tensor, target: torch.Tensor, *, pos_weight: float) -> torch.Tensor:
    weight = torch.as_tensor(float(pos_weight), dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits.reshape(-1), target.to(logits.dtype).reshape(-1), pos_weight=weight)


def multiclass_loss(logits: torch.Tensor, target: torch.Tensor, *, weights: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, target.long().reshape(-1), weight=weights.to(device=logits.device, dtype=logits.dtype))


def regression_loss(prediction: torch.Tensor, target: torch.Tensor, *, delta: float = 1.0) -> torch.Tensor:
    if float(delta) <= 0:
        raise ValueError("Huber delta must be positive")
    return F.huber_loss(prediction.reshape(-1), target.to(prediction.dtype).reshape(-1), delta=float(delta))


def breslow_cox_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Mean negative Cox partial likelihood with exact Breslow tied-time sets."""

    risk = risk.reshape(-1)
    time = time.reshape(-1)
    event = event.reshape(-1)
    if not (risk.numel() == time.numel() == event.numel()):
        raise ValueError("risk, time, and event lengths differ")
    if risk.numel() == 0:
        raise ValueError("Cox loss requires a non-empty risk set")
    if not torch.isfinite(risk).all() or not torch.isfinite(time).all() or not torch.isfinite(event).all():
        raise ValueError("Cox risk, time, and event values must be finite")
    if bool(torch.any(time <= 0).detach().cpu()):
        raise ValueError("Cox event/censoring times must be strictly positive")
    if bool(torch.any((event != 0) & (event != 1)).detach().cpu()):
        raise ValueError("Cox event indicators must be binary 0/1")

    order = torch.argsort(time, descending=True, stable=True)
    sorted_time = time[order]
    sorted_risk = risk[order]
    sorted_event = event[order].to(dtype=sorted_risk.dtype)
    _, tie_counts = torch.unique_consecutive(sorted_time, return_counts=True)
    tie_ends = torch.cumsum(tie_counts, dim=0) - 1
    log_denominator_at_time = torch.logcumsumexp(sorted_risk, dim=0)[tie_ends]
    log_denominator = torch.repeat_interleave(log_denominator_at_time, tie_counts)
    observed = sorted_event.sum()
    if float(observed.detach().cpu()) <= 0:
        raise ValueError("Cox loss requires at least one observed event")
    return -((sorted_risk - log_denominator) * sorted_event).sum() / observed


def trapezoidal_auprc(target: Sequence[int], probability: Sequence[float]) -> float:
    target_array = _integer_vector(target, "binary target")
    probability_array = np.asarray(probability, dtype=float).reshape(-1)
    if len(target_array) != len(probability_array):
        raise ValueError("Binary target and probability lengths differ")
    if np.unique(target_array).size != 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(target_array, probability_array)
    return float(auc(recall, precision))


def binary_metrics(
    target: Sequence[int], probability: Sequence[float], *, threshold: float = 0.5
) -> dict[str, float]:
    y = _integer_vector(target, "binary target")
    probability_array = np.asarray(probability, dtype=float).reshape(-1)
    if len(y) != len(probability_array) or not np.isfinite(probability_array).all():
        raise ValueError("Binary targets and probabilities must be aligned and finite")
    predicted = (probability_array >= float(threshold)).astype(int)
    return {
        "auroc": float(roc_auc_score(y, probability_array)) if np.unique(y).size == 2 else float("nan"),
        "auprc": trapezoidal_auprc(y, probability_array),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
    }


def multiclass_metrics(target: Sequence[int], probabilities: np.ndarray) -> dict[str, float]:
    y = _integer_vector(target, "multiclass target")
    probability_array = np.asarray(probabilities, dtype=float)
    if probability_array.ndim != 2 or len(y) != len(probability_array):
        raise ValueError("Multiclass probabilities must have shape [samples, classes]")
    if not np.isfinite(probability_array).all() or np.any(probability_array < 0):
        raise ValueError("Multiclass probabilities must be finite and nonnegative")
    if not np.allclose(probability_array.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Multiclass probability rows must sum to one")
    # Softmax output is commonly float32. Renormalize in float64 before
    # passing it to scikit-learn, whose log-loss sum check is intentionally
    # tighter than the public validation tolerance above.
    probability_array = probability_array / probability_array.sum(axis=1, keepdims=True)
    n_classes = int(probability_array.shape[1])
    if n_classes < 2 or np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("Multiclass targets are incompatible with the probability columns")
    predicted = np.argmax(probability_array, axis=1)
    return {
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "accuracy": float(accuracy_score(y, predicted)),
        "log_loss": float(log_loss(y, probability_array, labels=np.arange(n_classes))),
    }


def regression_metrics(target: Sequence[float], prediction: Sequence[float]) -> dict[str, float]:
    y = _finite_vector(target, "regression target")
    predicted = _finite_vector(prediction, "regression prediction")
    if len(y) != len(predicted):
        raise ValueError("Regression target and prediction lengths differ")
    spearman = float("nan")
    if np.unique(y).size > 1 and np.unique(predicted).size > 1:
        spearman = float(spearmanr(y, predicted).statistic)
    return {
        "spearman": spearman,
        "rmse": float(mean_squared_error(y, predicted) ** 0.5),
        "mae": float(mean_absolute_error(y, predicted)),
        "r2": float(r2_score(y, predicted)),
    }


def harrell_c_index(time: Sequence[float], event: Sequence[int], risk: Sequence[float]) -> float:
    time_array = _finite_vector(time, "survival time")
    event_array = _integer_vector(event, "survival event")
    risk_array = _finite_vector(risk, "survival risk")
    if not (len(time_array) == len(event_array) == len(risk_array)):
        raise ValueError("Survival time, event, and risk lengths differ")
    if np.any(time_array <= 0) or not set(event_array.tolist()).issubset({0, 1}):
        raise ValueError("Survival requires positive times and binary event indicators")
    permissible = 0
    concordant = 0.0
    for left in range(len(time_array)):
        for right in range(left + 1, len(time_array)):
            earlier: tuple[int, int] | None = None
            if time_array[left] < time_array[right] and event_array[left] == 1:
                earlier = (left, right)
            elif time_array[right] < time_array[left] and event_array[right] == 1:
                earlier = (right, left)
            elif time_array[left] == time_array[right] and event_array[left] != event_array[right]:
                earlier = (left, right) if event_array[left] == 1 else (right, left)
            if earlier is None:
                continue
            permissible += 1
            event_index, comparison_index = earlier
            if risk_array[event_index] > risk_array[comparison_index]:
                concordant += 1.0
            elif risk_array[event_index] == risk_array[comparison_index]:
                concordant += 0.5
    return float(concordant / permissible) if permissible else float("nan")


@dataclass
class HeadFitResult:
    model: LowRankBilinearHead
    task: str
    params: dict[str, Any]
    history: tuple[dict[str, float | int | str], ...]
    target_scaler: MedianIQRTargetScaler | None = None


def fit_head(
    tokens: np.ndarray,
    *,
    task: str,
    target: Sequence[Any] | None = None,
    time: Sequence[float] | None = None,
    event: Sequence[int] | None = None,
    rank: int,
    learning_rate: float,
    epochs: int,
    weight_decay: float | None = None,
    batch_size: int | None = None,
    n_classes: int | None = None,
    huber_delta: float = 1.0,
    seed: int = 0,
    device: str = "auto",
    deterministic: bool = True,
) -> HeadFitResult:
    """Fit one bilinear head without changing or standardizing its token input."""

    task = _validate_task(task)
    values = np.asarray(tokens)
    if values.ndim != 3 or values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("tokens must be a non-empty finite [samples, genes, dim] array")
    if int(epochs) < 1 or float(learning_rate) <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    if weight_decay is None:
        weight_decay = 0.0 if task == "survival" else 1e-4
    if float(weight_decay) < 0:
        raise ValueError("weight_decay must be nonnegative")
    resolved_device = resolve_device(str(device))
    seed_everything(int(seed), deterministic=bool(deterministic))

    n_samples, n_genes, token_dim = map(int, values.shape)
    target_scaler: MedianIQRTargetScaler | None = None
    class_weight: float | np.ndarray | None = None
    target_array: np.ndarray | None = None
    time_array: np.ndarray | None = None
    event_array: np.ndarray | None = None
    if task == "survival":
        if target is not None:
            raise ValueError("Survival fit uses time/event, not target")
        if time is None or event is None:
            raise ValueError("Survival fit requires time and event")
        time_array = _finite_vector(time, "survival time").astype(np.float32)
        event_array = _integer_vector(event, "survival event").astype(np.float32)
        if len(time_array) != n_samples or len(event_array) != n_samples:
            raise ValueError("Survival outcomes do not align with tokens")
        if np.any(time_array <= 0) or not set(event_array.astype(int).tolist()).issubset({0, 1}):
            raise ValueError("Survival requires positive times and binary event indicators")
        if int(event_array.sum()) < 1:
            raise ValueError("Survival training requires at least one event")
        if batch_size is not None and int(batch_size) < n_samples:
            raise ValueError("Cox minibatching is forbidden; the complete training risk set is required")
    else:
        if target is None:
            raise ValueError(f"{task} fit requires target")
        if task == "binary":
            target_array = _integer_vector(target, "binary target").astype(np.float32)
            class_weight = binary_pos_weight(target_array)
        elif task == "multiclass":
            raw_target = _integer_vector(target, "multiclass target")
            if n_classes is None:
                n_classes = int(raw_target.max()) + 1
            class_weight = multiclass_weights(raw_target, int(n_classes))
            target_array = raw_target.astype(np.int64)
        else:
            raw_target = _finite_vector(target, "regression target")
            target_scaler = MedianIQRTargetScaler().fit(raw_target)
            target_array = target_scaler.transform(raw_target)
        if len(target_array) != n_samples:
            raise ValueError("Training target does not align with tokens")

    model = LowRankBilinearHead(
        n_genes,
        token_dim,
        int(rank),
        task,
        n_classes=n_classes,
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    history: list[dict[str, float | int | str]] = []
    if task == "survival":
        survival_values = np.asarray(values, dtype=np.float32)
        if not survival_values.flags.writeable:
            survival_values = survival_values.copy()
        x = torch.as_tensor(survival_values, device=resolved_device)
        t = torch.as_tensor(time_array, device=resolved_device)
        e = torch.as_tensor(event_array, device=resolved_device)
        for epoch in range(1, int(epochs) + 1):
            model.train()
            loss = breslow_cox_loss(model(x), t, e)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "risk_set_mode": "full_breslow",
                    "risk_set_n": n_samples,
                    "optimizer_steps": 1,
                }
            )
    else:
        effective_batch_size = n_samples if batch_size is None else int(batch_size)
        if effective_batch_size < 1:
            raise ValueError("batch_size must be positive or None")
        rng = np.random.default_rng(int(seed))
        if isinstance(class_weight, np.ndarray):
            multiclass_weight_tensor = torch.as_tensor(class_weight, device=resolved_device)
        else:
            multiclass_weight_tensor = None
        for epoch in range(1, int(epochs) + 1):
            model.train()
            order = rng.permutation(n_samples)
            total_loss = 0.0
            total_rows = 0
            steps = 0
            for start in range(0, n_samples, effective_batch_size):
                indices = order[start : start + effective_batch_size]
                x = torch.as_tensor(np.asarray(values[indices], dtype=np.float32), device=resolved_device)
                if task == "multiclass":
                    y = torch.as_tensor(target_array[indices], dtype=torch.long, device=resolved_device)
                else:
                    y = torch.as_tensor(target_array[indices], dtype=torch.float32, device=resolved_device)
                output = model(x)
                if task == "binary":
                    loss = binary_loss(output, y, pos_weight=float(class_weight))
                elif task == "multiclass":
                    assert multiclass_weight_tensor is not None
                    loss = multiclass_loss(output, y, weights=multiclass_weight_tensor)
                else:
                    loss = regression_loss(output, y, delta=float(huber_delta))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(indices)
                total_rows += len(indices)
                steps += 1
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(total_loss / total_rows),
                    "optimizer_steps": steps,
                }
            )

    model.eval()
    return HeadFitResult(
        model=model,
        task=task,
        params={
            "rank": int(rank),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "epochs": int(epochs),
            "batch_size": None if task == "survival" else batch_size,
            "seed": int(seed),
        },
        history=tuple(history),
        target_scaler=target_scaler,
    )


def predict_head(
    model: LowRankBilinearHead,
    tokens: np.ndarray,
    *,
    device: str = "auto",
    batch_size: int = 64,
    target_scaler: MedianIQRTargetScaler | None = None,
) -> np.ndarray:
    """Predict in task coordinates; regression is returned in original units."""

    values = np.asarray(tokens)
    if values.ndim != 3 or values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("tokens must be a non-empty finite [samples, genes, dim] array")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    resolved_device = resolve_device(str(device))
    model = model.to(resolved_device).eval()
    output: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(values), int(batch_size)):
            batch_values = np.asarray(
                values[start : start + int(batch_size)], dtype=np.float32
            )
            if not batch_values.flags.writeable:
                batch_values = batch_values.copy()
            batch = torch.as_tensor(batch_values, device=resolved_device)
            value = model(batch)
            if model.task == "binary":
                value = torch.sigmoid(value)
            elif model.task == "multiclass":
                value = torch.softmax(value, dim=1)
            output.append(value.detach().cpu().numpy())
    predictions = np.concatenate(output, axis=0)
    if model.task == "regression":
        if target_scaler is None:
            raise ValueError("Regression prediction requires the fitted target scaler")
        predictions = target_scaler.inverse_transform(predictions)
    return np.asarray(predictions)


def predict_fit(result: HeadFitResult, tokens: np.ndarray, **kwargs: Any) -> np.ndarray:
    return predict_head(result.model, tokens, target_scaler=result.target_scaler, **kwargs)


_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "ranks": [16],
        "learning_rates": [3e-4],
        "inner_epochs": 3,
        "final_epochs": 5,
    },
    "default": {
        "ranks": [16, 32, 64],
        "learning_rates": [3e-4],
        "inner_epochs": 8,
        "final_epochs": 10,
    },
    "thorough": {
        "ranks": [8, 16, 32, 64],
        "learning_rates": [1e-4, 3e-4, 1e-3],
        "inner_epochs": 15,
        "final_epochs": 20,
    },
}


def expand_candidates(
    preset: str,
    task: str,
    *,
    custom_candidates: Iterable[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Expand an optimization preset into deterministic candidate records."""

    task = _validate_task(task)
    default_weight_decay = 0.0 if task == "survival" else 1e-4
    if custom_candidates is not None:
        candidates = []
        for index, raw in enumerate(custom_candidates):
            required = {"rank", "learning_rate", "weight_decay", "epochs"}
            missing = required.difference(raw)
            unknown = set(raw).difference(required)
            if missing or unknown:
                raise ValueError(
                    f"Custom candidate {index} has missing={sorted(missing)} unknown={sorted(unknown)}"
                )
            candidate = {
                "rank": int(raw["rank"]),
                "learning_rate": float(raw["learning_rate"]),
                "weight_decay": float(raw["weight_decay"]),
                "inner_epochs": int(raw["epochs"]),
                "final_epochs": int(raw["epochs"]),
            }
            _validate_candidate(candidate)
            candidates.append(candidate)
        if not candidates:
            raise ValueError("custom_candidates must not be empty")
        return candidates

    preset = str(preset).strip().lower()
    if preset not in _PRESETS:
        raise ValueError(f"Unknown optimization preset {preset!r}; expected {sorted(_PRESETS)} or custom candidates")
    definition = _PRESETS[preset]
    candidates = [
        {
            "rank": int(rank),
            "learning_rate": float(learning_rate),
            "weight_decay": float(default_weight_decay),
            "inner_epochs": int(definition["inner_epochs"]),
            "final_epochs": int(definition["final_epochs"]),
        }
        for rank in definition["ranks"]
        for learning_rate in definition["learning_rates"]
    ]
    for candidate in candidates:
        _validate_candidate(candidate)
    return candidates


def _validate_candidate(candidate: dict[str, Any]) -> None:
    if int(candidate["rank"]) < 1:
        raise ValueError("Candidate rank must be positive")
    if float(candidate["learning_rate"]) <= 0 or float(candidate["weight_decay"]) < 0:
        raise ValueError("Candidate learning_rate must be positive and weight_decay nonnegative")
    if int(candidate["inner_epochs"]) < 1 or int(candidate["final_epochs"]) < 1:
        raise ValueError("Candidate epoch counts must be positive")


def candidate_for_stage(candidate: dict[str, Any], stage: str) -> dict[str, Any]:
    stage = str(stage).strip().lower()
    if stage not in {"inner", "final"}:
        raise ValueError("stage must be 'inner' or 'final'")
    _validate_candidate(candidate)
    return {
        "rank": int(candidate["rank"]),
        "learning_rate": float(candidate["learning_rate"]),
        "weight_decay": float(candidate["weight_decay"]),
        "epochs": int(candidate[f"{stage}_epochs"]),
    }


def select_best_candidate(
    candidates: Sequence[dict[str, Any]], scores: Sequence[float], *, task: str
) -> dict[str, Any]:
    """Select by task metric with lower-rank/lower-learning-rate tie breaks."""

    task = _validate_task(task)
    if not candidates or len(candidates) != len(scores):
        raise ValueError("candidates and scores must be non-empty and aligned")
    records = []
    for index, (candidate, score) in enumerate(zip(candidates, scores)):
        _validate_candidate(candidate)
        score = float(score)
        if not np.isfinite(score):
            continue
        primary = score if task == "regression" else -score
        records.append(
            (
                primary,
                int(candidate["rank"]),
                float(candidate["learning_rate"]),
                float(candidate["weight_decay"]),
                index,
                dict(candidate),
            )
        )
    if not records:
        raise RuntimeError("No candidate produced a finite selection score")
    return min(records, key=lambda record: record[:-1])[-1]


# Short aliases useful to pipeline callers.
cox_breslow_loss = breslow_cox_loss
cox_partial_likelihood = breslow_cox_loss
concordance_index = harrell_c_index
RegressionTargetScaler = MedianIQRTargetScaler
