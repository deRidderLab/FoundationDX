"""Fit frozen pathway and mutation readouts with the saved patient splits."""

import argparse
import csv
import os

import numpy as np

from .paper_biology import (
    EARLY, MODEL, MUTATION, OUT, P3, PROGRAMS, masked_inputs, read_json, steps, write_npz,
)


RIDGE_GRID = np.logspace(-5, 3, 17)
MUTATION_COLUMNS = ("epoch0", "best", "expression")


def centered(values, groups):
    result = values.copy()
    for cancer in np.unique(groups):
        select = groups == cancer
        result[select] -= result[select].mean(axis=0)
    return result


def within_r2(y, prediction, groups):
    residual = centered(prediction - y, groups)
    reference = centered(y, groups)
    return 1 - (residual ** 2).sum(axis=0) / (reference ** 2).sum(axis=0)


def withheld_score(values, train):
    """Create the expression score using withheld genes and training-only scaling."""
    scale = values[train].std(axis=0)
    variable = scale > 1e-8
    means = values[train].mean(axis=0)
    return ((values[:, variable] - means[variable]) / scale[variable]).mean(axis=1)


def ridge_solutions(features, target, groups, train, test, penalties):
    train_groups = groups[train]
    fit_features = features[train].astype(np.float64)
    eval_features = features[test].astype(np.float64)
    for cancer in np.unique(train_groups):
        fit_rows = train_groups == cancer
        avg = fit_features[fit_rows].mean(axis=0)
        fit_features[fit_rows] -= avg
        eval_features[groups[test] == cancer] -= avg
    scales = fit_features.std(axis=0)
    nonconstant = scales > 1e-8
    fit_features = np.ascontiguousarray(fit_features[:, nonconstant] / scales[nonconstant])
    eval_features = np.ascontiguousarray(eval_features[:, nonconstant] / scales[nonconstant])
    width = fit_features.shape[1]
    kernel = (fit_features @ fit_features.T) / width
    cross = (eval_features @ fit_features.T) / width
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    eigenvalues = np.maximum(eigenvalues, 0)
    y = centered(target[train], train_groups)
    coeff = (eigenvectors.T @ y)[:, None] / (eigenvalues[:, None] + np.asarray(penalties))
    return (cross @ eigenvectors) @ coeff


def masked_readouts():
    rows, cohort, profiles, visible, withheld = masked_inputs()
    groups = np.array([p["cancer"] for p in cohort])
    patient_splits = read_json(P3 / "splits.json")
    fit, tune, test = (np.asarray(patient_splits[key]) for key in ("fit", "tune", "test"))
    if not np.array_equal(np.sort(np.concatenate([fit, tune, test])), np.arange(len(groups))):
        raise ValueError("Invalid or overlapping pathway regression splits")
    refit = np.concatenate([fit, tune])
    features = []
    for step in steps():
        with np.load(OUT / f"masked_features_{step:06d}.npz") as data:
            if not np.array_equal(rows, data["rows"]) or not np.array_equal(visible, data["visible"]):
                raise ValueError("Pathway features use different tumors or visible genes")
            features.append(data["features"])
    predictions, targets, penalties, held_out_scores = [], [], [], []
    for i, (name, hidden, available) in enumerate(zip(PROGRAMS.values(), withheld, visible)):
        hidden_expression = profiles[np.ix_(rows, hidden)].astype(np.float64)
        target_tune = withheld_score(hidden_expression, fit)
        target_test = withheld_score(hidden_expression, refit)
        baselines = profiles[np.ix_(rows, available)]
        preds, chosen = [], []
        for matrix in (features[0][i], features[1][i], baselines):
            validation = ridge_solutions(matrix, target_tune, groups, fit, tune, RIDGE_GRID)
            tune_r2 = within_r2(target_tune[tune, None], validation, groups[tune])
            alpha = RIDGE_GRID[tune_r2.argmax()]
            prediction = ridge_solutions(matrix, target_test, groups, refit, test, [alpha])[:, 0]
            preds.append(prediction)
            chosen.append(alpha)
        predictions.append(np.array(preds).T)
        targets.append(target_test[test])
        penalties.append(chosen)
        result = within_r2(target_test[test, None], np.array(preds).T, groups[test])
        held_out_scores.append(result)
        print(name, np.round(result, 4), "penalties", chosen, flush=True)
    write_npz(
        "masked_scores.npz", scores=np.array(held_out_scores), predictions=np.array(predictions),
        targets=np.array(targets), alphas=np.array(penalties), test_rows=rows[test],
        cancers=groups[test], accessions=np.array(list(PROGRAMS)),
        withheld_sizes=np.array([len(genes) for genes in withheld]),
        visible_sizes=np.array([len(genes) for genes in visible]), steps=np.array(steps()),
    )


def expression_coordinates(expression):
    """Preserve every dot product for an equivalent L2 logistic expression fit."""
    matrix = expression.astype(np.float64) / np.sqrt(expression.shape[1])
    gram = matrix @ matrix.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    positive = eigenvalues > 1e-12 * eigenvalues[-1]
    features = eigenvectors[:, positive] * np.sqrt(eigenvalues[positive])
    np.testing.assert_allclose(features @ features.T, gram, atol=1e-9, rtol=1e-9)
    return features


def mutation_readouts():
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
    from fdx_m1000_72k_study.mutation import eval_logreg_head, saved_result

    expr = np.load(MUTATION / "model_input.npy", mmap_mode="r")
    patients = read_json(MUTATION / "patients.json")
    patient_ids = np.array([p["patient"] for p in patients])
    cancers = np.array([p["cancer"] for p in patients])
    folds = pd.read_csv(EARLY / "prepared/fold_assignments.csv")
    task_panel = pd.read_csv(EARLY / "prepared/task_panel.csv")
    cfg = read_json(EARLY / "config/mutation.json")
    source = EARLY / "mutation" / MODEL / "step_000000"
    _, trained = steps()
    with np.load(OUT / f"mutation_features_{trained:06d}.npz") as data:
        np.testing.assert_array_equal(data["rows"], np.arange(len(patients)))
        trained_features = data["features"]
    if set(folds.task_id) != set(task_panel.task_id):
        raise ValueError("Mutation fold tasks differ from the frozen task panel")
    row_by_patient = {(cancer, patient): i for i, (cancer, patient) in enumerate(zip(cancers, patient_ids))}
    if len(row_by_patient) != len(patients):
        raise ValueError("The prepared mutation cohort contains duplicate patients")
    # The frozen fold table retains row numbers from its original expression file.
    folds["prepared_row"] = [
        row_by_patient[cancer, patient] for cancer, patient in zip(folds.cancer, folds.patient_id)
    ]

    fold_metrics, tests, predictions, assignments, labels = [], [], [], [], []
    for cancer, cancer_tasks in task_panel.groupby("cancer", sort=True):
        rows = np.flatnonzero(cancers == cancer)
        expression = expression_coordinates(expr[rows])
        for task in cancer_tasks.sort_values("target").itertuples():
            task_folds = folds[folds.task_id == task.task_id].sort_values("patient_id")
            if len(task_folds) != task.n_total or task_folds.y.sum() != task.n_pos:
                raise ValueError("Mutation prevalence differs from the frozen task panel")
            for fold in range(1, 6):
                train = task_folds[task_folds.fold != fold]
                test = task_folds[task_folds.fold == fold]
                train_idx, test_idx = train.prepared_row.to_numpy(), test.prepared_row.to_numpy()
                train_y, test_y = train.y.to_numpy(), test.y.to_numpy()
                if len(test) == 0 or set(train.patient_id) & set(test.patient_id) or len(np.unique(test_y)) != 2:
                    raise ValueError("Invalid mutation outer fold")
                folder = source / cancer / task.task_id / f"fold_{fold}"
                metadata = read_json(folder / "pma_native.json")
                saved_result(folder, "pma_native", test.patient_id.tolist(), test_y, metadata["identity"])
                initial = pd.read_csv(folder / "pma_native.predictions.csv.gz").probability.to_numpy()
                best, best_metadata = eval_logreg_head(
                    trained_features[train_idx], train_y, trained_features[test_idx], test_y,
                    cfg, feature_standardize=False,
                )
                raw, raw_metadata = eval_logreg_head(
                    expression[np.searchsorted(rows, train_idx)], train_y,
                    expression[np.searchsorted(rows, test_idx)], test_y,
                    cfg, c_grid=[.001, .01, .1, 1, 10, 100, 1000], feature_standardize=False,
                )
                metric = dict(task=task.task_id, cancer=cancer, gene=task.target, fold=fold,
                              n=len(test), positives=int(test_y.sum()))
                for method, prob, details in zip(MUTATION_COLUMNS, (initial, best, raw),
                                                  (metadata["metrics"], best_metadata, raw_metadata)):
                    metric[f"auroc_{method}"] = roc_auc_score(test_y, prob)
                    metric[f"ap_{method}"] = average_precision_score(test_y, prob)
                    metric[f"c_{method}"] = details["best_c"]
                fold_metrics.append(metric)
                tests.append(test_idx)
                predictions.append(np.column_stack([initial, best, raw]))
                assignments.extend([(task.task_id, fold)] * len(test))
                labels.append(test_y)
            print(task.task_id, "all five outer folds", flush=True)

    if len(fold_metrics) != 5 * len(task_panel) or len(set(assignments)) != len(fold_metrics):
        raise ValueError("Missing mutation estimates")
    temp = OUT / f".mutation_scores.{os.getpid()}.csv"
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_metrics[0]))
        writer.writeheader()
        writer.writerows(fold_metrics)
    os.replace(temp, OUT / "mutation_scores.csv")
    task_ids, fold_ids = zip(*assignments)
    write_npz(
        "mutation_predictions.npz", task_ids=np.array(task_ids), fold=np.array(fold_ids),
        rows=np.concatenate(tests), labels=np.concatenate(labels), predictions=np.concatenate(predictions),
        methods=np.array(MUTATION_COLUMNS), steps=np.array(steps()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("masked", "mutation"))
    args = parser.parse_args()
    if args.probe == "masked":
        masked_readouts()
    else:
        mutation_readouts()
