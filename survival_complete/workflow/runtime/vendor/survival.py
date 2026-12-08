from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common.core import seed_everything
from .preprocessing import permissible_pairs


@dataclass
class PooledFeatureStandardizer:
    """Training-only StandardScaler for fixed patient-level embeddings."""

    scaler: StandardScaler | None = None
    n_features: int | None = None

    def fit(self, values: np.ndarray) -> "PooledFeatureStandardizer":
        array = np.asarray(values, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 1:
            raise ValueError(
                "Pooled features must be a nonempty two-dimensional matrix"
            )
        if not np.isfinite(array).all():
            raise ValueError("Pooled features contain non-finite values")
        self.n_features = int(array.shape[1])
        self.scaler = StandardScaler().fit(array)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.scaler is None or self.n_features is None:
            raise RuntimeError("PooledFeatureStandardizer is not fitted")
        array = np.asarray(values, dtype=np.float32)
        if array.ndim != 2 or int(array.shape[1]) != self.n_features:
            raise ValueError(
                "Pooled feature dimension differs from the fitted transform: "
                f"expected {self.n_features}, got {array.shape if array.ndim == 2 else array.ndim}"
            )
        if not np.isfinite(array).all():
            raise ValueError("Pooled features contain non-finite values")
        return self.scaler.transform(array).astype(np.float32)

    def deployment_contract(self) -> dict[str, Any]:
        if self.scaler is None or self.n_features is None:
            raise RuntimeError("PooledFeatureStandardizer is not fitted")
        return {
            "type": "training_only_pooled_feature_standardization",
            "n_features": self.n_features,
            "scaler_mean": np.asarray(self.scaler.mean_, dtype=float).tolist(),
            "scaler_scale": np.asarray(self.scaler.scale_, dtype=float).tolist(),
            "scaler_var": np.asarray(self.scaler.var_, dtype=float).tolist(),
            "n_samples_seen": int(self.scaler.n_samples_seen_),
        }


def concordance_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)
    if not (len(time) == len(event) == len(risk)):
        raise ValueError("time, event, and risk lengths differ")
    permissible = 0
    concordant = 0.0
    for i in range(len(time)):
        for j in range(i + 1, len(time)):
            earlier = None
            if time[i] < time[j] and event[i] == 1:
                earlier = (i, j)
            elif time[j] < time[i] and event[j] == 1:
                earlier = (j, i)
            elif time[i] == time[j] and event[i] != event[j]:
                earlier = (i, j) if event[i] == 1 else (j, i)
            if earlier is None:
                continue
            permissible += 1
            left, right = earlier
            if risk[left] > risk[right]:
                concordant += 1.0
            elif risk[left] == risk[right]:
                concordant += 0.5
    return float(concordant / permissible) if permissible else float("nan")


def _shared_breslow():
    from .cox import breslow_loss
    return breslow_loss


def cox_partial_likelihood(risk, time, event):
    return _shared_breslow()(risk, time, event)


def _normalise_strata(strata: Iterable[Any], n_rows: int) -> np.ndarray:
    values = np.asarray(list(strata), dtype=object).reshape(-1)
    if len(values) != int(n_rows):
        raise ValueError(f"strata length {len(values)} differs from row count {n_rows}")
    labels = np.asarray([str(value).strip() for value in values], dtype=str)
    invalid = np.isin(np.char.lower(labels), ["", "nan", "none", "<na>"])
    if invalid.any():
        raise ValueError("strata contain missing or empty labels")
    return labels


def stratified_cox_partial_likelihood(
    risk,
    time,
    event,
    strata: Iterable[Any],
    *,
    aggregation: str = "equal_mean",
):
    labels = _normalise_strata(strata, int(time.numel()))
    return _shared_breslow()(risk, time, event, strata=labels, aggregation=aggregation)


def _torch_modules():
    import torch
    import torch.nn as nn

    return torch, nn


class LinearCox:
    @staticmethod
    def build(n_features: int):
        _, nn = _torch_modules()

        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(int(n_features), 1)

            def forward(self, x):
                return self.linear(x).squeeze(-1)

        return Module()


class MLPCox:
    @staticmethod
    def build(
        n_features: int,
        *,
        hidden1: int = 1024,
        hidden2: int = 256,
        dropout: float = 0.3,
        dropout2: bool = True,
    ):
        _, nn = _torch_modules()

        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                layers: list[Any] = [
                    nn.Linear(int(n_features), int(hidden1)),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(hidden1), int(hidden2)),
                    nn.ReLU(),
                ]
                if bool(dropout2):
                    layers.append(nn.Dropout(float(dropout)))
                layers.append(nn.Linear(int(hidden2), 1))
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x).squeeze(-1)

        return Module()


class BulkRNABERTMLPCox:
    """Frozen 256-D BulkRNABERT embedding head used by the LODO benchmark."""

    @staticmethod
    def build(n_features: int):
        _, nn = _torch_modules()
        if int(n_features) != 256:
            raise ValueError(
                "BulkRNABERTMLPCox requires exactly 256 pooled embedding features; "
                f"got {n_features}"
            )

        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(256, 512),
                    nn.SELU(),
                    nn.Linear(512, 256),
                    nn.SELU(),
                    nn.LayerNorm(256),
                    nn.Linear(256, 1),
                )

            def forward(self, x):
                return self.net(x).squeeze(-1)

        return Module()


class BilinearCox:
    @staticmethod
    def build(n_genes: int, d_model: int, rank: int, *, gene_projection=None):
        torch, nn = _torch_modules()
        projection = None if gene_projection is None else torch.as_tensor(gene_projection, dtype=torch.float32)
        if projection is not None and (tuple(projection.shape) != (n_genes, d_model) or projection.requires_grad):
            raise ValueError('Expected a fixed gene-by-embedding projection')

        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                self.U = nn.Parameter(torch.randn(int(n_genes), int(rank)) * 0.01)
                self.V = nn.Parameter(torch.randn(int(d_model), int(rank)) * 0.01)
                self.head = nn.Linear(int(rank), 1)
                self.register_buffer('gene_projection', projection, persistent=False)

            def features(self, tokens):
                if self.gene_projection is not None:
                    return tokens @ (self.U * (self.gene_projection @ self.V))
                projected = torch.einsum("bgd,dr->bgr", tokens, self.V)
                return torch.einsum("bgr,gr->br", projected, self.U)

            def forward(self, tokens):
                if self.gene_projection is not None:
                    # Contract the bilinear factors before multiplying by sample expression.
                    coefficients = (self.U * (self.gene_projection @ self.V)) @ self.head.weight.T
                    return (tokens @ coefficients).squeeze(-1) + self.head.bias
                return self.head(self.features(tokens)).squeeze(-1)

        return Module()


def validate_full_batch_contract(config: dict[str, Any]) -> None:
    training = config.get("training", config)
    if training.get("cox_risk_set_mode") != "full":
        raise ValueError("cox_risk_set_mode must be 'full'")

    def walk(value: Any, location: str = "training") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_location = f"{location}.{key}"
                if key in {"batch_size", "cox_batch_size", "training_batch_size"}:
                    raise ValueError(f"Cox minibatching is forbidden: {child_location}")
                walk(child, child_location)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{location}[{index}]")

    walk(training)


def fit_full_batch_cox(
    x_train: np.ndarray,
    event_train: np.ndarray,
    time_train: np.ndarray,
    *,
    model,
    lr: float,
    epochs: int,
    l2: float,
    device: str,
    seed: int,
    strata: Iterable[Any] | None = None,
    stratum_loss_aggregation: str = "equal_mean",
) -> tuple[Any, list[dict[str, Any]]]:
    """Fit with one optimizer step per epoch over complete pooled/stratified risk sets."""
    torch, _ = _torch_modules()
    seed_everything(int(seed), deterministic_torch=True)
    x = torch.as_tensor(np.asarray(x_train, dtype=np.float32), device=device)
    event = torch.as_tensor(np.asarray(event_train, dtype=np.float32), device=device)
    time = torch.as_tensor(np.asarray(time_train, dtype=np.float32), device=device)
    if not (x.shape[0] == event.numel() == time.numel()):
        raise ValueError("Training feature and outcome row counts differ")
    if int(event.sum().detach().cpu()) < 1:
        raise ValueError("Training data have no events")
    strata_array = _normalise_strata(strata, len(event)) if strata is not None else None
    if stratum_loss_aggregation != "equal_mean":
        raise ValueError("stratum_loss_aggregation must equal 'equal_mean'")
    if strata_array is None:
        risk_set_sizes = {"pooled": int(len(event))}
        risk_set_events = {"pooled": int(event.sum().detach().cpu())}
        risk_set_mode = "pooled_full"
    else:
        risk_set_sizes = {
            label: int(np.sum(strata_array == label))
            for label in sorted(set(strata_array.tolist()))
        }
        event_array = np.asarray(event_train, dtype=int)
        risk_set_events = {
            label: int(event_array[strata_array == label].sum())
            for label in risk_set_sizes
        }
        empty_event_strata = [label for label, count in risk_set_events.items() if count < 1]
        if empty_event_strata:
            raise ValueError(
                "Every Cox stratum requires at least one event; no events in "
                f"{empty_event_strata}"
            )
        risk_set_mode = "stratified_full"
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(l2))
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        risk = model(x)
        loss = (
            cox_partial_likelihood(risk, time, event)
            if strata_array is None
            else stratified_cox_partial_likelihood(
                risk,
                time,
                event,
                strata_array,
                aggregation=stratum_loss_aggregation,
            )
        )
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):raise ValueError('Nonfinite full-risk-set Cox loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('Nonfinite Cox gradient')
        optimizer.step()
        history.append(
            {
                "epoch": epoch,
                "cox_loss": float(loss.detach().cpu()),
                "risk_set_n": int(len(event)),
                "risk_set_mode": risk_set_mode,
                "n_risk_sets": len(risk_set_sizes),
                "risk_set_n_by_stratum": dict(risk_set_sizes),
                "risk_set_events_by_stratum": dict(risk_set_events),
                "stratum_loss_aggregation": (
                    stratum_loss_aggregation if strata_array is not None else None
                ),
                "optimizer_steps": 1,
            }
        )
    return model, history


def predict_risk(model, x: np.ndarray, *, device: str, chunk_size: int = 64) -> np.ndarray:
    """Memory chunking for inference only; it does not alter the Cox risk set."""
    torch, _ = _torch_modules()
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(x), max(1, int(chunk_size))):
            tensor = torch.as_tensor(np.asarray(x[start : start + chunk_size], dtype=np.float32), device=device)
            output.append(model(tensor).detach().cpu().numpy().reshape(-1))
    return np.concatenate(output) if output else np.empty(0, dtype=float)


@dataclass(frozen=True)
class SelectionResult:
    params: dict[str, Any]
    mean_cindex: float
    trials: tuple[dict[str, Any], ...]
    fold_audit: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class InnerFoldPlan:
    """Deterministic inner-validation split with an explicit eligibility audit."""

    fold_index: int
    fold_id: str
    train_index: np.ndarray
    valid_index: np.ndarray
    validation_datasets: tuple[str, ...]
    eligible: bool
    reasons: tuple[str, ...]
    audit: dict[str, Any]


def dataset_lodo_fold_plan(
    event: np.ndarray,
    time: np.ndarray,
    groups: Iterable[Any],
    eligibility: dict[str, Any],
) -> tuple[InnerFoldPlan, ...]:
    """Build exhaustive, lexicographically ordered leave-one-dataset-out folds.

    The same thresholds used for outer LODO eligibility are applied to every
    nested split. Ineligible folds remain in the returned audit plan but must
    not be fitted. This is required for melanoma PFS, where holding out Yan
    leaves an all-event training set with no censored observations.
    """

    event_array = np.asarray(event, dtype=int).reshape(-1)
    time_array = np.asarray(time, dtype=float).reshape(-1)
    if len(event_array) != len(time_array):
        raise ValueError("Event and time row counts differ")
    group_array = _normalise_strata(groups, len(event_array))
    required = {
        "min_test_samples",
        "min_train_samples",
        "min_train_events",
        "min_train_censored",
        "min_test_permissible_pairs",
        "min_train_permissible_pairs",
    }
    absent = sorted(required - set(eligibility))
    if absent:
        raise ValueError(f"Inner dataset LODO eligibility lacks thresholds: {absent}")

    plans: list[InnerFoldPlan] = []
    for fold_index, heldout in enumerate(sorted(set(group_array.tolist())), start=1):
        valid_index = np.flatnonzero(group_array == heldout)
        train_index = np.flatnonzero(group_array != heldout)
        train_event = event_array[train_index]
        valid_event = event_array[valid_index]
        train_time = time_array[train_index]
        valid_time = time_array[valid_index]
        train_pairs = permissible_pairs(train_time, train_event)
        valid_pairs = permissible_pairs(valid_time, valid_event)
        checks = {
            "test_samples": (len(valid_index), int(eligibility["min_test_samples"])),
            "train_samples": (len(train_index), int(eligibility["min_train_samples"])),
            "train_events": (int(train_event.sum()), int(eligibility["min_train_events"])),
            "train_censored": (
                int(len(train_event) - train_event.sum()),
                int(eligibility["min_train_censored"]),
            ),
            "test_permissible_pairs": (
                int(valid_pairs),
                int(eligibility["min_test_permissible_pairs"]),
            ),
            "train_permissible_pairs": (
                int(train_pairs),
                int(eligibility["min_train_permissible_pairs"]),
            ),
        }
        reasons = tuple(
            f"{name}={observed}<{minimum}"
            for name, (observed, minimum) in checks.items()
            if observed < minimum
        )
        empty_event_strata = [
            label
            for label in sorted(set(group_array[train_index].tolist()))
            if int(event_array[train_index][group_array[train_index] == label].sum()) < 1
        ]
        reasons = reasons + tuple(
            f"train_stratum_events[{label}]=0<1" for label in empty_event_strata
        )
        audit = {
            "fold_index": fold_index,
            "fold_id": f"dataset_lodo__{heldout}",
            "strategy": "dataset_lodo",
            "validation_datasets": [heldout],
            "eligible": not reasons,
            "reasons": list(reasons),
            "n_train": int(len(train_index)),
            "n_validation": int(len(valid_index)),
            "train_events": int(train_event.sum()),
            "validation_events": int(valid_event.sum()),
            "train_censored": int(len(train_event) - train_event.sum()),
            "validation_censored": int(len(valid_event) - valid_event.sum()),
            "train_permissible_pairs": int(train_pairs),
            "validation_permissible_pairs": int(valid_pairs),
        }
        plans.append(
            InnerFoldPlan(
                fold_index=fold_index,
                fold_id=str(audit["fold_id"]),
                train_index=train_index,
                valid_index=valid_index,
                validation_datasets=(heldout,),
                eligible=not reasons,
                reasons=reasons,
                audit=audit,
            )
        )
    if len(plans) < 2:
        raise ValueError("Dataset LODO inner validation requires at least two datasets")
    if sum(plan.eligible for plan in plans) < 3:
        excluded = {
            plan.validation_datasets[0]: list(plan.reasons)
            for plan in plans
            if not plan.eligible
        }
        raise ValueError(
            "Dataset LODO inner validation requires at least three eligible folds; "
            f"excluded={excluded}"
        )
    return tuple(plans)


def stratified_folds(
    event: np.ndarray,
    n_splits: int,
    seed: int,
    strata: Iterable[Any] | None = None,
):
    event = np.asarray(event, dtype=int)
    if strata is None:
        if np.sum(event == 1) < n_splits or np.sum(event == 0) < n_splits:
            raise ValueError(f"Need at least {n_splits} events and censored samples for inner CV")
        split_labels = event
    else:
        strata_array = _normalise_strata(strata, len(event))
        insufficient = []
        for label in sorted(set(strata_array.tolist())):
            values = event[strata_array == label]
            n_events = int(np.sum(values == 1))
            n_censored = int(np.sum(values == 0))
            if n_events < int(n_splits) or n_censored < int(n_splits):
                insufficient.append(f"{label}(events={n_events},censored={n_censored})")
        if insufficient:
            raise ValueError(
                f"Need at least {n_splits} events and censored samples in every stratum; "
                + ", ".join(insufficient)
            )
        split_labels = np.asarray(
            [f"{label}\x1f{status}" for label, status in zip(strata_array, event)],
            dtype=str,
        )
    splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    return list(splitter.split(np.zeros(len(event)), split_labels))


def stratified_concordance_index(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    strata: Iterable[Any],
) -> float:
    """Equal-weight macro C-index over cohort-specific comparable pairs."""

    labels = _normalise_strata(strata, len(time))
    scores = [
        concordance_index(
            np.asarray(time)[labels == label],
            np.asarray(event)[labels == label],
            np.asarray(risk)[labels == label],
        )
        for label in sorted(set(labels.tolist()))
    ]
    finite = [float(score) for score in scores if np.isfinite(score)]
    return float(np.mean(finite)) if finite else float("nan")


def build_seeded_model(builder, params: dict[str, Any], values: np.ndarray, seed: int):
    """Bind initialization to its own seed before allocating any model weights."""
    seed_everything(int(seed), deterministic_torch=True)
    return builder(params, values)


def select_full_batch_params(
    x: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    grid: list[dict[str, Any]],
    build_model: Callable[[dict[str, Any], np.ndarray], Any],
    preprocess_fold: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None,
    fold_feature_provider: Callable[
        [int, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, dict[str, Any]]
    ] | None = None,
    inner_folds: int,
    inner_seed: int,
    device: str,
    prediction_chunk_size: int,
    strata: Iterable[Any] | None = None,
    stratum_loss_aggregation: str = "equal_mean",
    inner_strategy: str = "stratified_patient",
    inner_groups: Iterable[Any] | None = None,
    inner_eligibility: dict[str, Any] | None = None,
) -> SelectionResult:
    x = np.asarray(x)
    event = np.asarray(event, dtype=int)
    time = np.asarray(time, dtype=float)
    if not (len(x) == len(event) == len(time)):
        raise ValueError("Feature, event, and time row counts differ")
    strata_array = _normalise_strata(strata, len(event)) if strata is not None else None
    if inner_strategy == "stratified_patient":
        raw_folds = stratified_folds(event, int(inner_folds), int(inner_seed), strata=strata_array)
        fold_plan = tuple(
            InnerFoldPlan(
                fold_index=index,
                fold_id=f"stratified_patient__{index}",
                train_index=train_index,
                valid_index=valid_index,
                validation_datasets=(),
                eligible=True,
                reasons=(),
                audit={
                    "fold_index": index,
                    "fold_id": f"stratified_patient__{index}",
                    "strategy": "stratified_patient",
                    "validation_datasets": [],
                    "eligible": True,
                    "reasons": [],
                },
            )
            for index, (train_index, valid_index) in enumerate(raw_folds, start=1)
        )
    elif inner_strategy == "dataset_lodo":
        if inner_groups is None or inner_eligibility is None:
            raise ValueError("dataset_lodo requires inner_groups and inner_eligibility")
        group_array = _normalise_strata(inner_groups, len(event))
        if strata_array is None or not np.array_equal(group_array, strata_array):
            raise ValueError("dataset_lodo requires Cox strata identical to inner dataset groups")
        fold_plan = dataset_lodo_fold_plan(event, time, group_array, inner_eligibility)
    else:
        raise ValueError(f"Unknown inner validation strategy: {inner_strategy!r}")
    folds = [plan for plan in fold_plan if plan.eligible]
    if preprocess_fold is not None and fold_feature_provider is not None:
        raise ValueError("preprocess_fold and fold_feature_provider are mutually exclusive")
    fold_features: dict[int, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    if fold_feature_provider is not None:
        for plan in folds:
            fold_index, train_index, valid_index = (
                plan.fold_index,
                plan.train_index,
                plan.valid_index,
            )
            supplied = fold_feature_provider(fold_index, train_index, valid_index)
            if len(supplied) != 3:
                raise ValueError("fold_feature_provider must return train, validation, audit")
            x_train_fold, x_valid_fold, audit = supplied
            x_train_fold = np.asarray(x_train_fold)
            x_valid_fold = np.asarray(x_valid_fold)
            if len(x_train_fold) != len(train_index) or len(x_valid_fold) != len(valid_index):
                raise ValueError("fold_feature_provider returned incorrect row counts")
            fold_features[fold_index] = (x_train_fold, x_valid_fold, dict(audit))
    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_score = -np.inf
    for grid_index, params in enumerate(grid):
        scores = []
        for plan in folds:
            fold_index, train_index, valid_index = (
                plan.fold_index,
                plan.train_index,
                plan.valid_index,
            )
            fold_audit: dict[str, Any] = {}
            if fold_feature_provider is not None:
                x_train, x_valid, fold_audit = fold_features[fold_index]
            else:
                x_train = x[train_index]
                x_valid = x[valid_index]
            if preprocess_fold is not None:
                x_train, x_valid = preprocess_fold(x_train, x_valid)
            seed = int(inner_seed) + grid_index * 1000 + fold_index
            model = build_seeded_model(build_model, params, x_train, seed)
            model, history = fit_full_batch_cox(
                x_train,
                event[train_index],
                time[train_index],
                model=model,
                lr=float(params["lr"]),
                epochs=int(params["epochs"]),
                l2=float(params.get("l2", params.get("weight_decay", 0.0))),
                device=device,
                seed=seed,
                strata=strata_array[train_index] if strata_array is not None else None,
                stratum_loss_aggregation=stratum_loss_aggregation,
            )
            risk = predict_risk(model, x_valid, device=device, chunk_size=prediction_chunk_size)
            if strata_array is None:
                score = concordance_index(time[valid_index], event[valid_index], risk)
                validation_by_stratum: dict[str, float] = {}
            else:
                validation_labels = strata_array[valid_index]
                validation_by_stratum = {
                    label: concordance_index(
                        time[valid_index][validation_labels == label],
                        event[valid_index][validation_labels == label],
                        risk[validation_labels == label],
                    )
                    for label in sorted(set(validation_labels.tolist()))
                }
                finite_scores = [
                    value for value in validation_by_stratum.values() if np.isfinite(value)
                ]
                score = float(np.mean(finite_scores)) if finite_scores else float("nan")
            scores.append(score)
            trials.append(
                {
                    "grid_index": grid_index,
                    "initialization_seed": seed,
                    "initialization_seed_policy": "before_model_construction_v1",
                    "train_index": train_index.astype(int).tolist(),
                    "valid_index": valid_index.astype(int).tolist(),
                    "training_history": history,
                    "inner_fold": fold_index,
                    "inner_fold_id": plan.fold_id,
                    "inner_strategy": inner_strategy,
                    "validation_datasets": list(plan.validation_datasets),
                    "params": dict(params),
                    "cindex": score,
                    "risk_set_n": int(len(train_index)),
                    "risk_set_mode": history[-1]["risk_set_mode"],
                    "n_risk_sets": history[-1]["n_risk_sets"],
                    "risk_set_n_by_stratum": history[-1]["risk_set_n_by_stratum"],
                    "risk_set_events_by_stratum": history[-1]["risk_set_events_by_stratum"],
                    "stratum_loss_aggregation": history[-1]["stratum_loss_aggregation"],
                    "validation_cindex_aggregation": (
                        "equal_mean_by_dataset"
                        if inner_strategy == "dataset_lodo"
                        else "equal_mean_by_stratum" if strata_array is not None else "pooled"
                    ),
                    "validation_cindex_by_stratum": validation_by_stratum,
                    "final_loss": history[-1]["cox_loss"],
                    "fold_preprocessing": fold_audit,
                }
            )
        finite_scores = [score for score in scores if np.isfinite(score)]
        if inner_strategy == "dataset_lodo" and len(finite_scores) != len(scores):
            mean_score = float("nan")
        else:
            mean_score = float(np.mean(finite_scores)) if finite_scores else float("nan")
        if np.isfinite(mean_score) and mean_score > best_score:
            best_score = mean_score
            best_params = dict(params)
    if best_params is None:
        raise RuntimeError("No inner-CV hyperparameter candidate produced a finite C-index")
    return SelectionResult(
        dict(best_params),
        float(best_score),
        tuple(trials),
        tuple(dict(plan.audit) for plan in fold_plan),
    )


def risk_set_audit(
    time: np.ndarray,
    event: np.ndarray,
    strata: Iterable[Any] | None = None,
) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "n": int(len(time)),
        "events": int(np.sum(event)),
        "censored": int(len(event) - np.sum(event)),
        "permissible_pairs": permissible_pairs(time, event),
        "risk_set_mode": "pooled_full" if strata is None else "stratified_full",
    }
    if strata is not None:
        labels = _normalise_strata(strata, len(time))
        audit["stratum_loss_aggregation"] = "equal_mean"
        audit["n_risk_sets"] = len(set(labels.tolist()))
        audit["by_stratum"] = {
            label: {
                "n": int(np.sum(labels == label)),
                "events": int(np.asarray(event)[labels == label].sum()),
                "censored": int(np.sum(labels == label) - np.asarray(event)[labels == label].sum()),
                "permissible_pairs": permissible_pairs(
                    np.asarray(time)[labels == label],
                    np.asarray(event)[labels == label],
                ),
            }
            for label in sorted(set(labels.tolist()))
        }
    return audit
