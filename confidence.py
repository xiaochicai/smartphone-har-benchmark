"""E07 held-out probability quality for the four selected classifiers."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def _class_order(estimator, labels):
    columns = {label: i for i, label in enumerate(estimator.classes_)}
    if set(columns) != set(labels):
        raise ValueError("Estimator classes do not match the dataset label order")
    return [columns[label] for label in labels]


def _scores(estimator, X, labels):
    scores = estimator.decision_function(X)
    if scores.shape != (len(X), len(labels)):
        raise ValueError("SVM calibration requires multiclass one-vs-rest decision scores")
    if not np.isfinite(scores).all():
        raise ValueError("SVM returned a non-finite decision score")
    return scores[:, _class_order(estimator, labels)]


def _svm_probabilities(estimator, X_dev, y_dev, groups_dev, folds, X_test, labels, fold_estimator_factory):
    svm = estimator.steps[-1][1]
    if svm.probability or svm.decision_function_shape != "ovr":
        raise ValueError("E07 requires SVC(probability=False, decision_function_shape='ovr')")

    fold_numbers = np.full(len(X_dev), -1, dtype=int)
    oof = np.empty((len(X_dev), len(labels)))
    fold_summary = []
    seen_groups = set()
    for fold, (train, validation) in enumerate(folds):
        train_groups = set(groups_dev[train])
        validation_groups = set(groups_dev[validation])
        if (
            train_groups & validation_groups
            or seen_groups & validation_groups
            or (fold_numbers[validation] >= 0).any()
        ):
            raise ValueError("Calibration folds overlap by participant or validation row")
        if len(np.unique(validation)) != len(validation) or not len(validation):
            raise ValueError("Empty or duplicate calibration validation rows")
        fold_estimator = clone(estimator) if fold_estimator_factory is None else fold_estimator_factory(train)
        fold_svm = fold_estimator.steps[-1][1]
        if not isinstance(fold_svm, SVC) or fold_svm.probability or fold_svm.decision_function_shape != "ovr":
            raise ValueError("Calibration fold requires the same SVC score convention as the final model")
        fold_estimator.fit(X_dev[train], y_dev[train])
        oof[validation] = _scores(fold_estimator, X_dev[validation], labels)
        fold_numbers[validation] = fold
        seen_groups.update(validation_groups)
        fold_summary.append({
            "fold": fold,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "train_participants": sorted(str(g) for g in train_groups),
            "validation_participants": sorted(str(g) for g in validation_groups),
            "model_params": {"C": float(fold_svm.C), "gamma": fold_svm.gamma},
        })
    if (fold_numbers < 0).any():
        raise ValueError("Calibration folds must predict every development row once")

    test_scores = _scores(estimator, X_test, labels)
    logits = np.empty_like(test_scores)
    coefficients = []
    for column, label in enumerate(labels):
        # A weak L2 penalty keeps the sigmoid fit finite even under separation.
        calibration = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        calibration.fit(oof[:, [column]], y_dev == label)
        slope = float(calibration.coef_[0, 0])
        intercept = float(calibration.intercept_[0])
        logits[:, column] = slope * test_scores[:, column] + intercept
        coefficients.append({"label": str(label), "slope": slope, "intercept": intercept})

    probability = expit(logits)
    normalizer = probability.sum(axis=1, keepdims=True)
    if not np.all(normalizer > 0):
        raise ValueError("SVM sigmoid outputs cannot be normalized")
    return probability / normalizer, oof, fold_numbers, {
        "method": "grouped_out_of_fold_ovr_sigmoid_then_row_normalization",
        "selection": "fixed_global_parameters" if fold_estimator_factory is None else "selection_within_calibration_training_fold",
        "folds": fold_summary,
        "final_model_params": {"C": float(svm.C), "gamma": svm.gamma},
        "coefficient": coefficients,
        "sigmoid_solver": "lbfgs",
        "sigmoid_C": 1e6,
        "sigmoid_max_iter": 1000,
    }


def _write_csv(path, header, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(path)


def write_confidence(
    output_dir,
    *,
    dataset,
    model,
    estimator,
    X_dev,
    y_dev,
    groups_dev,
    folds,
    X_test,
    y_test,
    groups_test,
    test_ids,
    labels,
    dev_ids=None,
    fold_estimator_factory=None,
):
    """Write held-out probabilities, metrics and reliability bins for one pipeline."""
    y_dev, y_test = np.asarray(y_dev), np.asarray(y_test)
    groups_dev, groups_test = np.asarray(groups_dev), np.asarray(groups_test)
    labels = np.asarray(labels)
    if not (len(X_dev) == len(y_dev) == len(groups_dev)):
        raise ValueError("Development features, labels and participant IDs must align")
    if not len(X_test) or not (len(X_test) == len(y_test) == len(test_ids) == len(groups_test)):
        raise ValueError("Test features, labels, participant IDs and row IDs must align")
    if len(np.unique(labels)) != len(labels) or not set(y_test) <= set(labels):
        raise ValueError("Invalid dataset label order")
    if set(groups_dev) & set(groups_test):
        raise ValueError("Development and test participants must be disjoint")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(estimator.steps[-1][1], SVC):
        probability, oof, fold_numbers, calibration = _svm_probabilities(
            estimator, X_dev, y_dev, groups_dev, folds, X_test, labels, fold_estimator_factory
        )
        ids = range(1, len(X_dev) + 1) if dev_ids is None else dev_ids
        _write_csv(
            output_dir / "calibration_oof.csv",
            ["sample_id", "participant", "actual", "fold", *[f"score_{i}" for i in range(len(labels))]],
            ((*row[:4], *row[4]) for row in zip(ids, groups_dev, y_dev, fold_numbers, oof, strict=True)),
        )
    else:
        probability = estimator.predict_proba(X_test)[:, _class_order(estimator, labels)]
        calibration = {"method": "native_predict_proba"}

    if probability.shape != (len(y_test), len(labels)) or (
        not np.isfinite(probability).all()
        or (probability < 0).any()
        or (probability > 1).any()
        or not np.allclose(probability.sum(axis=1), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Estimator probabilities are invalid")
    probability = probability / probability.sum(axis=1, keepdims=True)

    predicted = labels[probability.argmax(axis=1)]
    confidence = probability.max(axis=1)
    correct = predicted == y_test
    label_columns = {label: column for column, label in enumerate(labels)}
    true_columns = np.fromiter((label_columns[label] for label in y_test), dtype=int)
    true_probability = probability[np.arange(len(y_test)), true_columns]
    epsilon = np.finfo(float).eps

    # Bins are [lower, upper), with the final bin also including exactly 1.
    edges = np.arange(11, dtype=float) / 10
    which_bin = np.searchsorted(edges[1:-1], confidence, side="right")
    rows = []
    ece = 0.0
    for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mask = which_bin == i
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else None
        accuracy = float(correct[mask].mean()) if count else None
        if count:
            ece += count / len(y_test) * abs(mean_confidence - accuracy)
        rows.append((i + 1, lower, upper, count, mean_confidence, accuracy))
    _write_csv(
        output_dir / "reliability.csv",
        ["bin", "lower", "upper", "count", "mean_confidence", "accuracy"],
        rows,
    )
    _write_csv(
        output_dir / "predictions.csv",
        [
            "sample_id", "participant", "actual", "predicted", "confidence", "correct",
            *[f"p_{i}" for i in range(len(labels))],
        ],
        (
            (*row[:5], int(row[5]), *row[6])
            for row in zip(test_ids, groups_test, y_test, predicted, confidence, correct, probability, strict=True)
        ),
    )
    summary = {
        "dataset": dataset,
        "model": model,
        "labels": labels.tolist(),
        "argmax_ties": "first_class_in_label_order",
        "n_test": len(y_test),
        "n_correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "mean_confidence_incorrect": float(confidence[~correct].mean()) if (~correct).any() else None,
        "log_loss": float(-np.log(np.clip(true_probability, epsilon, 1)).mean()),
        "ece": ece,
        "ece_bins": 10,
        "calibration": calibration,
    }
    temporary_summary = output_dir / "summary.json.tmp"
    temporary_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary_summary.replace(output_dir / "summary.json")
    return summary
