"""Compare tuning protocols on the same untouched WISDM participants."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from run_experiments import (
    MODELS, ROOT, SEED, dump_json, grouped_folds, hard_summary, load_datasets,
    make_model, predictions, select,
)


def main():
    data = next(d for d in load_datasets(ROOT.parent / "datasets") if d.name == "wisdm")
    grouped = grouped_folds(data.y_dev, data.groups_dev)
    random = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
                  .split(data.X_dev, data.y_dev))
    target = ROOT / "results" / "same_unseen_wisdm"
    protocol = {"seed": SEED, "test_participants": np.unique(data.groups_test).tolist(),
                "development_windows": len(data.y_dev), "test_windows": len(data.y_test),
                "schemes": {}}
    with threadpool_limits(limits=1):
        for name, folds in (("grouped_participant_cv", grouped), ("random_window_cv", random)):
            scheme = {"shared_participants_per_fold": [
                len(np.intersect1d(data.groups_dev[train], data.groups_dev[valid]))
                for train, valid in folds
            ], "models": {}}
            protocol["schemes"][name] = scheme
            for model in MODELS:
                params, candidates = select(model, data.X_dev, data.y_dev, folds, data.labels)
                fit = make_model(model, params).fit(data.X_dev, data.y_dev)
                pred = fit.predict(data.X_test)
                metrics, _ = hard_summary(data.labels, data.y_test, pred, data.groups_test, False)
                predictions(target / name / model / "test_predictions.csv",
                            data.test_ids, data.groups_test, data.y_test, pred)
                scheme["models"][model] = {"params": params, "candidates": candidates, "test": metrics}
                print(name, model, params, metrics["metrics"]["macro_f1"], flush=True)
    dump_json(target / "comparison.json", protocol)


if __name__ == "__main__":
    main()

