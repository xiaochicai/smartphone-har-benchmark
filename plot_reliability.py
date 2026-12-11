"""Render the E07 reliability figure from completed prediction artifacts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_reliability(result_root, output):
    dataset_names = {"uci": "UCI HAR", "wisdm": "WISDM"}
    models = ("LR", "SVM", "RF", "GNB")
    colors = ("#136f79", "#62449b", "#a94a17", "#23579a")
    dataset_paths = {path.name.lower(): path for path in result_root.iterdir() if path.is_dir()}
    uci_key = next((key for key in dataset_paths if key.replace("_", "").replace(" ", "") in ("uci", "ucihar")), "uci")
    groups = ((uci_key, dataset_names["uci"]), ("wisdm", dataset_names["wisdm"]))
    figure, axes = plt.subplots(2, 4, figsize=(9.8, 6.1), sharex=True, sharey=True, layout="constrained")
    figure.get_layout_engine().set(hspace=0.07)
    for (dataset, name), row in zip(groups, axes, strict=True):
        model_paths = {path.name.upper(): path for path in dataset_paths[dataset].iterdir() if path.is_dir()}
        for model, color, axis in zip(models, colors, row, strict=True):
            folder = model_paths[model]
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            with (folder / "reliability.csv").open(encoding="utf-8", newline="") as stream:
                bins = [record for record in csv.DictReader(stream) if int(record["count"])]

            confidence = [float(record["mean_confidence"]) for record in bins]
            accuracy = [float(record["accuracy"]) for record in bins]
            weight = [16 + 100 * int(record["count"]) / summary["n_test"] for record in bins]
            title = f"{name} · {model}" + (" (cal.)" if model == "SVM" else "")
            axis.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=21)
            axis.plot([0, 1], [0, 1], linestyle="--", color="#7c8494", linewidth=1, zorder=1)
            axis.plot(confidence, accuracy, color=color, linewidth=1, alpha=0.7, zorder=2)
            axis.scatter(confidence, accuracy, s=weight, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            axis.text(
                0, 1.025,
                f"ECE {summary['ece']:.3f}  ·  Log loss {summary['log_loss']:.3f}",
                transform=axis.transAxes, va="bottom", fontsize=8,
            )
            axis.set(xlim=(-0.045, 1.045), ylim=(-0.045, 1.045), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
            axis.set_aspect("equal")
            axis.grid(alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
    figure.supxlabel(
        "Mean predicted confidence within bin\n"
        "Dashed diagonal shows perfect calibration. Larger markers indicate more windows.",
        fontsize=10,
    )
    figure.supylabel("Observed accuracy within bin")
    figure.suptitle("Held-out reliability by model and dataset", fontsize=14, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path, help="Path to the run's E07 directory")
    parser.add_argument("output", type=Path, help="Destination PNG or PDF path")
    args = parser.parse_args()
    plot_reliability(args.result_root, args.output)
