"""Compare fixed participant holdouts with one stratified random window split."""
import json

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from run_experiments import (
    MODELS, ROOT, SEED, dump_json, hard_summary, load_datasets, make_model, predictions,
)


def main():
    results = ROOT / "results"
    output = results / "window_split_comparison"
    summary = {
        "seed": SEED,
        "protocol": "Pool windows, stratify on class, match fixed test count, reuse selected parameters.",
        "datasets": {},
    }
    with threadpool_limits(limits=1):
        for data in load_datasets(ROOT.parent / "datasets"):
            X = np.concatenate((data.X_dev, data.X_test))
            y = np.concatenate((data.y_dev, data.y_test))
            groups = np.concatenate((data.groups_dev, data.groups_test))
            ids = np.concatenate((data.dev_ids, data.test_ids))
            train, test = train_test_split(
                np.arange(len(y)), test_size=len(data.y_test), stratify=y, random_state=SEED,
            )
            overlap = np.intersect1d(groups[train], groups[test])
            record = {
                "train_windows": len(train), "test_windows": len(test),
                "train_participants": len(np.unique(groups[train])),
                "test_participants": len(np.unique(groups[test])),
                "shared_participants": overlap.tolist(),
                "models": {},
            }
            summary["datasets"][data.name] = record
            for model in MODELS:
                source = results / "E01" / data.name / model / "metrics.json"
                baseline = json.loads(source.read_text(encoding="utf-8"))
                params = baseline["selected_params"]
                fitted = make_model(model, params).fit(X[train], y[train])
                pred = fitted.predict(X[test])
                random_scores, _ = hard_summary(data.labels, y[test], pred, groups[test], False)
                fixed = baseline["test"]["metrics"]
                random = random_scores["metrics"]
                record["models"][model] = {
                    "selected_params": params, "participant_holdout": fixed, "random_window": random,
                    "delta_percentage_points": {
                        key: 100 * (random[key] - fixed[key]) for key in ("accuracy", "macro_f1")
                    },
                }
                predictions(output / data.name / model / "test_predictions.csv",
                            ids[test], groups[test], y[test], pred)
                print(f"{data.name} {model}: macro-F1 {fixed['macro_f1']:.4f} -> {random['macro_f1']:.4f}", flush=True)
            dump_json(output / data.name / "split.json", {
                "train_sample_ids": ids[train].tolist(), "test_sample_ids": ids[test].tolist(),
            })
    dump_json(output / "comparison.json", summary)


if __name__ == "__main__":
    main()

