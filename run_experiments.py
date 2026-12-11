"""Participant-separated experiments for the EC503 HAR project."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
MODELS = ("LR", "SVM", "RF", "GNB")
EXPERIMENTS = {
    "E01": "Main benchmark",
    "E02": "Training data efficiency",
    "E03": "PCA and feature correlation",
    "E04": "Computational efficiency",
    "E05": "Class-level error analysis",
    "E06": "Nested cross-validation",
    "E07": "Prediction confidence",
}
BENCHMARK_OUTPUTS = ("E01", "E04", "E05")
BENCHMARK_SETTINGS_REQUIRED = {"E02", "E07"}
DEFAULT_STRICT_CALIBRATION = True
WISDM_TEST = (11, 12, 13, 18, 25, 28, 30, 35)
SEED = 503
BOOTSTRAPS = 2000
FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
GRIDS = {
    "LR": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "SVM": {"C": [1.0, 10.0, 100.0], "gamma": ["scale", 0.001, 0.01]},
    "RF": {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5]},
    "GNB": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3]},
}
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


@dataclass(frozen=True)
class Dataset:
    name: str
    labels: tuple[str, ...]
    X_dev: np.ndarray
    y_dev: np.ndarray
    groups_dev: np.ndarray
    dev_ids: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    groups_test: np.ndarray
    test_ids: np.ndarray
    inputs: tuple[Path, ...]


def load_datasets(data_root: Path) -> list[Dataset]:
    har = data_root / "HAR" / "UCI HAR Dataset"
    har_labels = dict(line.split() for line in (har / "activity_labels.txt").read_text().splitlines())
    har_splits = []
    har_files = [har / "activity_labels.txt", har / "features.txt"]
    for split in ("train", "test"):
        x, y, groups = [har / split / f"{prefix}_{split}.txt" for prefix in ("X", "y", "subject")]
        har_files.extend((x, y, groups))
        features = np.loadtxt(x)
        labels = np.array([har_labels[str(value)] for value in np.loadtxt(y, dtype=int)])
        subjects = np.loadtxt(groups, dtype=int)
        ids = np.array([f"{split}:{row + 1}" for row in range(len(labels))])
        har_splits.extend((features, labels, subjects, ids))
    uci = Dataset("uci_har", tuple(har_labels.values()), *har_splits, tuple(har_files))

    arff = data_root / "WISDM" / "WISDM_ar_v1.1_transformed.arff"
    with arff.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if line.strip().casefold() == "@data":
                break
        else:
            raise ValueError(f"Missing @data marker in {arff}")
        rows = [
            (line_number + offset, next(csv.reader([line.strip()])))
            for offset, line in enumerate(source, start=1)
            if line.strip() and not line.lstrip().startswith("%")
        ]
    if any(len(row) != 46 for _, row in rows):
        raise ValueError(f"Inconsistent ARFF row width in {arff}")
    features = np.array([
        [float(value) if value.strip() not in ("", "?") else np.nan for value in row[2:-1]]
        for _, row in rows
    ])
    labels = np.array([row[-1].strip() for _, row in rows])
    subjects = np.array([int(row[1]) for _, row in rows])
    ids = np.array([f"arff:{number}" for number, _ in rows])
    is_test = np.isin(subjects, WISDM_TEST)
    columns = (features, labels, subjects, ids)
    wisdm = Dataset(
        "wisdm", ("Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"),
        *(value[~is_test] for value in columns), *(value[is_test] for value in columns), (arff,),
    )
    for data, sizes, width in ((uci, (7352, 2947), 561), (wisdm, (4330, 1088), 43)):
        for X, y, groups, ids, size in (
            (data.X_dev, data.y_dev, data.groups_dev, data.dev_ids, sizes[0]),
            (data.X_test, data.y_test, data.groups_test, data.test_ids, sizes[1]),
        ):
            if (
                X.shape != (size, width) or len(y) != size or len(groups) != size
                or len(np.unique(ids)) != size or set(y) != set(data.labels)
                or np.isinf(X).any()
            ):
                raise ValueError(f"Data validation failed: {data.name}")
        if np.intersect1d(data.groups_dev, data.groups_test).size:
            raise ValueError(f"Development and test participants overlap: {data.name}")
    return [uci, wisdm]


def grouped_folds(y, groups, n_splits=3):
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups))
    for train, valid in folds:
        if np.intersect1d(groups[train], groups[valid]).size or set(y[train]) != set(y):
            raise ValueError("Invalid grouped fold")
    return folds


def make_model(model, params=None, pca=None, *, lr_solver=None):
    if lr_solver is None:
        lr_solver = "newton-cg" if pca is not None else "lbfgs"
    classifiers = {
        "LR": LogisticRegression(max_iter=10000, tol=1e-6, solver=lr_solver),
        "SVM": SVC(kernel="rbf", probability=False),
        "RF": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
        "GNB": GaussianNB(),
    }
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
             ("scale", StandardScaler())]
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, svd_solver="randomized", random_state=SEED)))
    steps.append(("model", classifiers[model].set_params(**(params or {}))))
    return Pipeline(steps)


def select(model, X, y, folds, labels, pca=None):
    def macro_f1(estimator, X_valid, y_valid):
        return f1_score(y_valid, estimator.predict(X_valid), labels=labels, average="macro",
                        zero_division=0)

    search = GridSearchCV(
        make_model(model, pca=pca), {f"model__{k}": v for k, v in GRIDS[model].items()},
        cv=folds, scoring=macro_f1, n_jobs=1, refit=False, error_score="raise",
    ).fit(X, y)
    params = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
    candidates = [
        {
            "params": {key.removeprefix("model__"): value for key, value in entry.items()},
            "mean_macro_f1": float(search.cv_results_["mean_test_score"][i]),
            "fold_macro_f1": [
                float(search.cv_results_[f"split{j}_test_score"][i]) for j in range(len(folds))
            ],
        }
        for i, entry in enumerate(search.cv_results_["params"])
    ]
    return params, candidates


def dump_json(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(file.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(file)


def dump_csv(file, columns, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(file.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    temporary.replace(file)


def metrics(matrices):
    diagonal = np.diagonal(matrices, axis1=-2, axis2=-1)
    support = matrices.sum(axis=-1)
    predicted = matrices.sum(axis=-2)

    def safe_ratio(numerator, denominator):
        return np.divide(numerator, denominator, where=denominator != 0,
                         out=np.zeros_like(denominator, dtype=float))

    precision = safe_ratio(diagonal, predicted)
    recall = safe_ratio(diagonal, support)
    f1 = safe_ratio(2 * diagonal, support + predicted)
    aggregate = np.stack((
        safe_ratio(diagonal.sum(axis=-1), support.sum(axis=-1)),
        precision.mean(axis=-1), recall.mean(axis=-1), f1.mean(axis=-1),
    ), axis=-1)
    return aggregate, precision, recall, f1, support


def intervals(values):
    bounds = np.quantile(values, [0.025, 0.975], axis=0).T
    return dict(zip(METRICS, bounds.tolist()))


def hard_summary(labels, truth, prediction, groups, bootstrap=True):
    matrix = confusion_matrix(truth, prediction, labels=labels)
    overall, precision, recall, f1, support = metrics(matrix)
    summary = {
        "metrics": dict(zip(METRICS, overall.tolist())),
        "classes": [
            {"label": label, "precision": float(p), "recall": float(r),
             "f1": float(f), "support": int(s)}
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        ],
        "confusion_matrix_rows_true": matrix.tolist(),
        "confusion_matrix_row_normalized": np.divide(
            matrix, support[:, None], where=support[:, None] != 0,
            out=np.zeros_like(matrix, dtype=float),
        ).tolist(),
    }
    draws = None
    if bootstrap:
        people = np.unique(groups)
        counts = np.array([
            confusion_matrix(truth[groups == p], prediction[groups == p], labels=labels)
            for p in people
        ])
        rng = np.random.default_rng(SEED)
        draw_indices = rng.integers(len(people), size=(BOOTSTRAPS, len(people)))
        draws = metrics(counts[draw_indices].sum(axis=1))[0]
        summary["participant_bootstrap_ci95"] = intervals(draws)
    return summary, draws


def predictions(file, ids, groups, y, pred, **extras):
    dump_csv(file, ["sample_id", "participant", "actual", "predicted", *extras],
             zip(ids, groups, y, pred, *extras.values()))


def fitted(model, params, X, y, pca=None, *, lr_solver=None):
    estimator = make_model(model, params, pca, lr_solver=lr_solver)
    start = time.perf_counter()
    estimator.fit(X, y)
    return estimator, time.perf_counter() - start


def main_result(data, model, folds, output):
    target = output / "E01" / data.name / model
    params, candidates = select(model, data.X_dev, data.y_dev, folds, data.labels)
    dump_json(target / "selected_params.json", {"params": params, "candidates": candidates})
    estimator, fit_seconds = fitted(model, params, data.X_dev, data.y_dev)
    hard_test = estimator.predict(data.X_test)
    start_times = []
    for _ in range(5):
        start = time.perf_counter()
        estimator.predict(data.X_test)
        start_times.append(time.perf_counter() - start)
    hard_dev = estimator.predict(data.X_dev)
    oof = np.empty_like(data.y_dev)
    fold_ids = np.full(len(oof), -1)
    fold_metrics = []
    for k, (train, valid) in enumerate(folds):
        cv = clone(estimator).fit(data.X_dev[train], data.y_dev[train])
        oof[valid] = cv.predict(data.X_dev[valid])
        fold_ids[valid] = k
        fold_metrics.append(hard_summary(data.labels, data.y_dev[valid], oof[valid],
                                         data.groups_dev[valid], bootstrap=False)[0]["metrics"])
    if np.any(fold_ids < 0):
        raise ValueError("Validation rows do not cover all development samples")
    predictions(target / "train_predictions.csv", data.dev_ids, data.groups_dev, data.y_dev, hard_dev)
    predictions(target / "oof_predictions.csv", data.dev_ids, data.groups_dev, data.y_dev, oof,
                fold=fold_ids)
    predictions(target / "test_predictions.csv", data.test_ids, data.groups_test, data.y_test, hard_test)
    train, train_draws = hard_summary(data.labels, data.y_dev, hard_dev, data.groups_dev)
    oof_summary, oof_draws = hard_summary(data.labels, data.y_dev, oof, data.groups_dev)
    test, test_draws = hard_summary(data.labels, data.y_test, hard_test, data.groups_test)
    dump_json(target / "metrics.json", {
        "labels": data.labels, "selected_params": params, "train": train, "oof": oof_summary,
        "test": test, "oof_folds": fold_metrics,
        "oof_fold_mean": {key: float(np.mean([f[key] for f in fold_metrics])) for key in METRICS},
    })
    dump_json(output / "E04" / data.name / model / "timing.json", {
        "fit_seconds": fit_seconds, "predict_batch_seconds": start_times,
        "prediction_ms_per_window": 1000 * median(start_times) / len(data.y_test),
        "test_batch_size": len(data.y_test), "warmup_batches": 1, "numerical_threads": 1,
        "rf_nodes": int(sum(tree.tree_.node_count for tree in estimator[-1].estimators_))
        if model == "RF" else None,
        "svm_support_vectors": estimator[-1].n_support_.tolist() if model == "SVM" else None,
    })
    dump_json(output / "E05" / data.name / model / "test_errors.json",
              {"labels": data.labels, **test})
    print(f"E01/E04/E05 {data.name} {model}: test macro-F1 {test['metrics']['macro_f1']:.4f}",
          flush=True)
    return params, estimator, {"train": train_draws, "oof": oof_draws, "test": test_draws}


def write_pairs(data, output, draws):
    for split in ("train", "oof", "test"):
        pairs = []
        for a, b in itertools.combinations(draws, 2):
            diff = draws[a][split] - draws[b][split]
            pairs.append({"model_a": a, "model_b": b, "difference_ci95": intervals(diff)})
        dump_json(output / "E01" / data.name / f"paired_{split}_ci95.json", pairs)


def nested_indices(labels, groups, seed):
    rng = np.random.default_rng(seed)
    ordering = []
    for person in np.unique(groups):
        for label in np.unique(labels):
            indices = rng.permutation(np.flatnonzero((groups == person) & (labels == label)))
            if len(indices):
                ordering.extend(zip((np.arange(len(indices)) + 0.5) / len(indices), indices,
                                    rng.random(len(indices))))
    order = np.array([index for _, index, _ in sorted(ordering, key=lambda x: (x[0], x[2]))])
    return {fraction: np.sort(order[:max(1, round(fraction * len(order)))]) for fraction in FRACTIONS}


def learning(data, selected, output):
    root = output / "E02" / data.name
    for seed in range(503, 508):
        for fraction, indices in nested_indices(data.y_dev, data.groups_dev, seed).items():
            target = root / str(seed) / str(round(100 * fraction))
            dump_csv(target / "dev_subset.csv", ["sample_id", "participant", "actual"],
                     zip(data.dev_ids[indices], data.groups_dev[indices], data.y_dev[indices]))
            for model, (params, _) in selected.items():
                fit, _ = fitted(model, params, data.X_dev[indices], data.y_dev[indices])
                pred = fit.predict(data.X_test)
                predictions(target / model / "test_predictions.csv", data.test_ids, data.groups_test,
                            data.y_test, pred)
                summary, _ = hard_summary(data.labels, data.y_test, pred, data.groups_test, False)
                dump_json(target / model / "metrics.json", {
                    "seed": seed, "fraction": fraction, "n_train": len(indices),
                    "n_train_groups": len(np.unique(data.groups_dev[indices])),
                    "selected_params": params, "metrics": summary["metrics"],
                })
        print(f"E02 {data.name} seed {seed} complete", flush=True)


def study_pca(data, folds, output, requested_models):
    describe_correlations(data, output)
    if "LR" in requested_models:
        check_pca_lr_baseline(data, output)
    for dimension in (100, 30, 10):
        for model in requested_models:
            target = output / "E03" / data.name / str(dimension) / model
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                params, candidates = select(model, data.X_dev, data.y_dev, folds, data.labels, dimension)
                fit, seconds = fitted(model, params, data.X_dev, data.y_dev, dimension)
            pred = fit.predict(data.X_test)
            summary, _ = hard_summary(data.labels, data.y_test, pred, data.groups_test)
            predictions(target / "test_predictions.csv", data.test_ids, data.groups_test, data.y_test, pred)
            dump_json(target / "metrics.json", {"labels": data.labels, "n_components": dimension,
                       "explained_variance_ratio_sum": float(fit["pca"].explained_variance_ratio_.sum()),
                       "fit_seconds": seconds, "selected_params": params, "candidates": candidates,
                       "lr_solver": fit[-1].solver if model == "LR" else None,
                       "lr_n_iter": fit[-1].n_iter_.tolist() if model == "LR" else None,
                       "test": summary})
            print(f"E03 {data.name} {dimension} {model} complete", flush=True)


def check_pca_lr_baseline(data, output):
    """Compare solvers at the same full-feature parameters and test rows."""
    existing = output / "E01" / data.name / "LR"
    if not (existing / "selected_params.json").exists():
        return
    params = json.loads((existing / "selected_params.json").read_text(encoding="utf-8"))["params"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator, seconds = fitted("LR", params, data.X_dev, data.y_dev, lr_solver="newton-cg")
    pred = estimator.predict(data.X_test)
    with (existing / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    if [row["sample_id"] for row in saved] != data.test_ids.tolist():
        raise ValueError("E01 full-dimensional LR test rows do not match E03")
    prior = np.array([row["predicted"] for row in saved])
    target = output / "E03" / data.name / "561" / "LR"
    predictions(target / "test_predictions.csv", data.test_ids, data.groups_test, data.y_test, pred)
    current, _ = hard_summary(data.labels, data.y_test, pred, data.groups_test)
    previous, _ = hard_summary(data.labels, data.y_test, prior, data.groups_test, bootstrap=False)
    dump_json(target / "metrics.json", {
        "labels": data.labels, "n_components": 561, "lr_solver": estimator[-1].solver,
        "lr_n_iter": estimator[-1].n_iter_.tolist(), "main_lr_solver": "lbfgs",
        "selected_params": params, "fit_seconds": seconds, "test": current,
        "main_test_metrics": previous["metrics"], "n_pred_changed_vs_main": int(np.sum(pred != prior)),
    })


def describe_correlations(data, output):
    """Describe development predictors using development-only median imputation."""
    imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(data.X_dev)
    varying = np.ptp(imputed, axis=0) > 0
    kept = np.flatnonzero(varying)
    correlation = np.corrcoef(imputed[:, varying], rowvar=False)
    absolute = np.abs(correlation[np.triu_indices(len(kept), k=1)])
    target = output / "E03" / data.name
    column_ids = [f"column_{i + 1:03d}" for i in kept]
    dump_csv(target / "development_correlations.csv", ["feature", *column_ids],
             ([label, *row] for label, row in zip(column_ids, correlation)))
    dump_json(target / "development_correlation_summary.json", {
        "constant_columns": (np.flatnonzero(~varying) + 1).tolist(),
        "n_pairs": len(absolute), "n_abs_at_least_0_90": int(np.sum(absolute >= 0.90)),
        "n_abs_at_least_0_99": int(np.sum(absolute >= 0.99)),
        "n_abs_near_1": int(np.sum(absolute >= 1 - 1e-12)),
        "absolute_quantile_levels": [0.25, 0.5, 0.75, 0.9, 0.99],
        "absolute_quantiles": np.quantile(absolute, [0.25, 0.5, 0.75, 0.9, 0.99]).tolist(),
    })


def study_nested(data, output, requested_models):
    root = output / "E06" / data.name
    outer = grouped_folds(data.y_dev, data.groups_dev, n_splits=5)
    for model in requested_models:
        fold_ids = np.full(len(data.y_dev), -1)
        pred = np.empty_like(data.y_dev)
        scores = []
        for k, (train, valid) in enumerate(outer):
            X, y, groups = data.X_dev[train], data.y_dev[train], data.groups_dev[train]
            inner = grouped_folds(y, groups)
            params, candidates = select(model, X, y, inner, data.labels)
            model_fit, _ = fitted(model, params, X, y)
            pred[valid] = model_fit.predict(data.X_dev[valid])
            fold_ids[valid] = k
            fold_summary, _ = hard_summary(data.labels, data.y_dev[valid], pred[valid],
                                           data.groups_dev[valid], bootstrap=False)
            scores.append({"fold": k, "selected_params": params, "candidates": candidates,
                           "outer_validation_groups": np.unique(data.groups_dev[valid]).tolist(),
                           "inner_validation_groups": [np.unique(groups[v]).tolist() for _, v in inner],
                           "metrics": fold_summary["metrics"]})
        predictions(root / model / "oof_predictions.csv", data.dev_ids, data.groups_dev,
                    data.y_dev, pred, fold=fold_ids)
        pooled, _ = hard_summary(data.labels, data.y_dev, pred, data.groups_dev)
        dump_json(root / model / "metrics.json", {
            "labels": data.labels, "outer_folds": scores, "oof": pooled,
            "mean": {key: float(np.mean([r["metrics"][key] for r in scores])) for key in METRICS},
            "sample_sd": {key: float(np.std([r["metrics"][key] for r in scores], ddof=1))
                          for key in METRICS},
        })
        print(f"E06 {data.name} {model} complete", flush=True)


def strict_calibration_factory(data, calibration_folds, output):
    outer_numbers = {train.tobytes(): k for k, (train, _) in enumerate(calibration_folds)}

    def build(train):
        X, y, groups = data.X_dev[train], data.y_dev[train], data.groups_dev[train]
        inner = grouped_folds(y, groups)
        params, candidates = select("SVM", X, y, inner, data.labels)
        number = outer_numbers[train.tobytes()]
        dump_json(output / "strict_inner_selection" / f"fold_{number}.json", {
            "outer_calibration_fold": number,
            "selection_training_groups": np.unique(groups).tolist(),
            "inner_validation_groups": [np.unique(groups[v]).tolist() for _, v in inner],
            "selected_params": params, "candidates": candidates,
        })
        return make_model("SVM", params)

    return build


def benchmark_models_for_run(data, models, requested, output):
    """Plan shared benchmark fits and any missing prerequisites."""
    if requested.intersection(BENCHMARK_OUTPUTS):
        return list(models)
    required = []
    for model in models:
        is_pca_reference = "E03" in requested and data.name == "uci_har" and model == "LR"
        if not is_pca_reference and not requested.intersection(BENCHMARK_SETTINGS_REQUIRED):
            continue
        folder = output / "E01" / data.name / model
        if not (folder / "selected_params.json").is_file() or (
            is_pca_reference and not (folder / "test_predictions.csv").is_file()
        ):
            required.append(model)
    return required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--experiments", nargs="+", choices=tuple(EXPERIMENTS),
                        default=list(EXPERIMENTS), help="Select experiments (default: all seven)")
    parser.add_argument("--datasets", nargs="+", choices=["uci_har", "wisdm"],
                        default=["uci_har", "wisdm"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--strict-calibration", action=argparse.BooleanOptionalAction, default=DEFAULT_STRICT_CALIBRATION,
                        help="Re-select SVM parameters only within each development calibration fold's training groups")
    args = parser.parse_args()
    requested = set(args.experiments)
    if requested == {"E03"} and "uci_har" not in args.datasets:
        parser.error("E03 runs only on UCI HAR; include uci_har in --datasets.")
    print("Requested: " + ", ".join(f"{code} {EXPERIMENTS[code]}"
                                     for code in EXPERIMENTS if code in requested), flush=True)
    print(f"Loading datasets from {args.data_root}", flush=True)
    data_list = [d for d in load_datasets(args.data_root) if d.name in args.datasets]
    benchmark_plan = {data.name: benchmark_models_for_run(data, args.models, requested, args.output)
                      for data in data_list}
    selected = {}
    folds_by_dataset = {}
    with threadpool_limits(limits=1):
        manifest = {
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "experiments": args.experiments, "models": args.models, "datasets": {},
            "benchmark_fits": benchmark_plan,
            "command_arguments": sys.argv[1:], "strict_calibration": args.strict_calibration and "E07" in args.experiments,
            "source_files": [input_details(path, ROOT) for path in
                             (ROOT / "run_experiments.py", ROOT / "confidence.py")],
            "grid": GRIDS, "seed": SEED, "bootstraps": BOOTSTRAPS, "wisdm_test": WISDM_TEST,
            "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "threadpools": threadpool_info(),
        }
        for data in data_list:
            folds = grouped_folds(data.y_dev, data.groups_dev)
            folds_by_dataset[data.name] = folds
            manifest["datasets"][data.name] = {
                "labels": data.labels, "development_shape": data.X_dev.shape,
                "test_shape": data.X_test.shape, "test_groups": np.unique(data.groups_test).tolist(),
                "validation_groups": [np.unique(data.groups_dev[v]).tolist() for _, v in folds],
                "inputs": [input_details(path, args.data_root) for path in data.inputs],
            }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        manifest_path = args.output / "runs" / f"{stamp}.json"
        dump_json(manifest_path, manifest)
        for data in data_list:
            folds = folds_by_dataset[data.name]
            selected[data.name] = {}
            benchmark_models = benchmark_plan[data.name]
            if benchmark_models:
                description = ("benchmark" if requested.intersection(BENCHMARK_OUTPUTS)
                               else "missing prerequisite benchmark")
                print(f"Starting {description} for {data.name}: {', '.join(benchmark_models)}",
                      flush=True)
                draws = {}
                for model in benchmark_models:
                    params, fit, draws[model] = main_result(data, model, folds, args.output)
                    selected[data.name][model] = (params, fit)
                if benchmark_models == args.models:
                    write_pairs(data, args.output, draws)
                print(f"Completed benchmark for {data.name}", flush=True)

            if requested.intersection(BENCHMARK_SETTINGS_REQUIRED):
                for model in args.models:
                    if model in selected[data.name]:
                        continue
                    file = args.output / "E01" / data.name / model / "selected_params.json"
                    params = json.loads(file.read_text(encoding="utf-8"))["params"]
                    fit = make_model(model, params)
                    if "E07" in requested:
                        fit.fit(data.X_dev, data.y_dev)
                    selected[data.name][model] = (params, fit)
        if "E07" in requested:
            from confidence import write_confidence

            for data in data_list:
                for model, (_, fit) in selected[data.name].items():
                    print(f"E07 {data.name} {model} start", flush=True)
                    target = args.output / "E07" / data.name / model
                    fold_factory = (
                        strict_calibration_factory(data, folds_by_dataset[data.name], target)
                        if args.strict_calibration and model == "SVM" else None
                    )
                    write_confidence(target, dataset=data.name,
                                     model=model, estimator=fit, X_dev=data.X_dev, y_dev=data.y_dev,
                                     groups_dev=data.groups_dev, folds=folds_by_dataset[data.name],
                                     X_test=data.X_test, y_test=data.y_test, groups_test=data.groups_test,
                                     test_ids=data.test_ids, labels=data.labels, dev_ids=data.dev_ids,
                                     fold_estimator_factory=fold_factory)
                    print(f"E07 {data.name} {model} complete", flush=True)
        if "E02" in requested:
            for data in data_list:
                print(f"E02 {data.name} start", flush=True)
                learning(data, selected[data.name], args.output)
        if "E03" in requested:
            for data in data_list:
                if data.name == "uci_har":
                    print(f"E03 {data.name} start", flush=True)
                    study_pca(data, folds_by_dataset[data.name], args.output, args.models)
        if "E06" in requested:
            for data in data_list:
                print(f"E06 {data.name} start", flush=True)
                study_nested(data, args.output, args.models)
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        dump_json(manifest_path, manifest)
        print(f"Run complete. Manifest: {manifest_path}", flush=True)


def input_details(path, root):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": checksum}


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Run failed: {error}. Completed outputs are retained.", file=sys.stderr, flush=True)
        raise
