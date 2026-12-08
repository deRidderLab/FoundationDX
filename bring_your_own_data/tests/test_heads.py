from __future__ import annotations

import numpy as np
import pytest
import torch

from foundationdx_byod.heads import (
    LowRankBilinearHead,
    MedianIQRTargetScaler,
    binary_metrics,
    breslow_cox_loss,
    candidate_for_stage,
    expand_candidates,
    fit_head,
    harrell_c_index,
    multiclass_metrics,
    predict_fit,
    regression_metrics,
    select_best_candidate,
)


def test_low_rank_features_match_explicit_math_and_task_shapes() -> None:
    torch.manual_seed(3)
    tokens = torch.randn(4, 3, 2)
    binary = LowRankBilinearHead(3, 2, 2, "binary")
    observed = binary.rank_features(tokens)
    expected = torch.zeros(4, 2)
    for sample in range(4):
        for component in range(2):
            expected[sample, component] = sum(
                binary.U[gene, component]
                * sum(tokens[sample, gene, dim] * binary.V[dim, component] for dim in range(2))
                for gene in range(3)
            )
    torch.testing.assert_close(observed, expected)
    assert binary(tokens).shape == (4,)
    assert LowRankBilinearHead(3, 2, 2, "multiclass", n_classes=3)(tokens).shape == (4, 3)
    survival = LowRankBilinearHead(3, 2, 2, "survival")
    assert survival.output.bias is None
    assert survival(tokens).shape == (4,)


def _manual_breslow(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    terms = []
    for index in np.flatnonzero(event == 1):
        terms.append(risk[index] - np.log(np.exp(risk[time >= time[index]]).sum()))
    return -float(np.mean(terms))


def test_breslow_loss_uses_complete_tied_risk_sets_and_is_permutation_invariant() -> None:
    risk = np.array([0.4, -0.2, 0.1, 0.8], dtype=np.float32)
    time = np.array([5.0, 5.0, 3.0, 1.0], dtype=np.float32)
    event = np.array([1, 1, 1, 0], dtype=np.float32)
    observed = breslow_cox_loss(torch.tensor(risk), torch.tensor(time), torch.tensor(event))
    assert float(observed) == pytest.approx(_manual_breslow(risk, time, event), abs=1e-7)
    permutation = np.array([1, 0, 2, 3])
    permuted = breslow_cox_loss(
        torch.tensor(risk[permutation]),
        torch.tensor(time[permutation]),
        torch.tensor(event[permutation]),
    )
    assert float(permuted) == pytest.approx(float(observed), abs=1e-7)
    with pytest.raises(ValueError, match="at least one observed event"):
        breslow_cox_loss(torch.tensor(risk), torch.tensor(time), torch.zeros(4))


def test_training_only_target_scaler_round_trip_and_heldout_invariance() -> None:
    train = np.array([1.0, 2.0, 4.0, 8.0])
    first = MedianIQRTargetScaler().fit(train)
    second = MedianIQRTargetScaler().fit(train)
    heldout = np.array([10.0, 1_000_000.0])
    second.transform(heldout)
    assert first.to_dict() == second.to_dict()
    np.testing.assert_allclose(first.inverse_transform(first.transform(train)), train)
    restored = MedianIQRTargetScaler.from_dict(first.to_dict())
    np.testing.assert_allclose(restored.transform(train), first.transform(train))


def test_metrics_cover_all_tasks() -> None:
    binary = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert binary == pytest.approx({"auroc": 1.0, "auprc": 1.0, "f1": 1.0, "balanced_accuracy": 1.0})
    multiclass = multiclass_metrics(
        [0, 1, 2],
        np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]]),
    )
    assert multiclass["macro_f1"] == 1.0
    assert multiclass["accuracy"] == 1.0
    regression = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert regression == pytest.approx({"spearman": 1.0, "rmse": 0.0, "mae": 0.0, "r2": 1.0})
    assert harrell_c_index([1, 2, 3], [1, 1, 0], [3, 2, 1]) == 1.0
    assert harrell_c_index([1, 2, 3], [1, 1, 0], [1, 2, 3]) == 0.0


def test_fit_predict_is_deterministic_and_regression_returns_original_units() -> None:
    rng = np.random.default_rng(11)
    tokens = rng.normal(size=(12, 4, 3)).astype(np.float32)
    target = np.array([0, 1] * 6)
    kwargs = dict(
        task="binary",
        target=target,
        rank=2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        epochs=2,
        batch_size=4,
        seed=19,
        device="cpu",
    )
    first = fit_head(tokens, **kwargs)
    second = fit_head(tokens, **kwargs)
    np.testing.assert_allclose(predict_fit(first, tokens, device="cpu"), predict_fit(second, tokens, device="cpu"))

    continuous = np.linspace(10.0, 21.0, len(tokens))
    fit = fit_head(
        tokens,
        task="regression",
        target=continuous,
        rank=2,
        learning_rate=1e-3,
        epochs=1,
        batch_size=6,
        seed=7,
        device="cpu",
    )
    prediction = predict_fit(fit, tokens, device="cpu")
    assert prediction.shape == (len(tokens),)
    assert fit.target_scaler is not None
    assert np.isfinite(prediction).all()


def test_survival_fit_is_bias_free_full_batch_only() -> None:
    tokens = np.arange(48, dtype=np.float32).reshape(6, 4, 2) / 20.0
    time = np.array([1, 2, 2, 4, 5, 6], dtype=float)
    event = np.array([1, 1, 0, 1, 0, 0], dtype=int)
    with pytest.raises(ValueError, match="minibatching is forbidden"):
        fit_head(
            tokens,
            task="survival",
            time=time,
            event=event,
            rank=2,
            learning_rate=1e-3,
            epochs=1,
            batch_size=3,
            device="cpu",
        )
    fit = fit_head(
        tokens,
        task="survival",
        time=time,
        event=event,
        rank=2,
        learning_rate=1e-3,
        epochs=2,
        batch_size=None,
        device="cpu",
    )
    assert fit.model.output.bias is None
    assert {row["risk_set_n"] for row in fit.history} == {len(tokens)}
    assert {row["optimizer_steps"] for row in fit.history} == {1}


def test_presets_custom_candidates_and_tie_breaks() -> None:
    quick = expand_candidates("quick", "binary")
    assert quick == [
        {
            "rank": 16,
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "inner_epochs": 3,
            "final_epochs": 5,
        }
    ]
    assert candidate_for_stage(quick[0], "final")["epochs"] == 5
    custom = expand_candidates(
        "custom",
        "survival",
        custom_candidates=[{"rank": 4, "learning_rate": 1e-3, "weight_decay": 0.0, "epochs": 2}],
    )
    assert custom[0]["inner_epochs"] == custom[0]["final_epochs"] == 2
    candidates = [
        {"rank": 16, "learning_rate": 3e-4, "weight_decay": 1e-4, "inner_epochs": 2, "final_epochs": 3},
        {"rank": 8, "learning_rate": 3e-4, "weight_decay": 1e-4, "inner_epochs": 2, "final_epochs": 3},
        {"rank": 8, "learning_rate": 1e-4, "weight_decay": 1e-4, "inner_epochs": 2, "final_epochs": 3},
    ]
    assert select_best_candidate(candidates, [0.8, 0.8, 0.8], task="binary") == candidates[2]
    assert select_best_candidate(candidates, [1.0, 1.0, 1.0], task="regression") == candidates[2]

