"""Generate report figures directly from saved benchmark and class-error results."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

DATASETS = (("uci_har", "UCI HAR"), ("wisdm", "WISDM"))
MODELS = ("LR", "SVM", "RF", "GNB")
INK = "#143347"
ACCENT = "#12786F"
DISPLAY_LABELS = {
    "WALKING": "Walk", "WALKING_UPSTAIRS": "Upstairs",
    "WALKING_DOWNSTAIRS": "Downstairs", "SITTING": "Sit",
    "STANDING": "Stand", "LAYING": "Lie down", "Walking": "Walk",
    "Jogging": "Jog", "Upstairs": "Upstairs", "Downstairs": "Downstairs",
    "Sitting": "Sit", "Standing": "Stand",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, output, name):
    for extension in ("pdf", "png"):
        file = output / f"{name}.{extension}"
        figure.savefig(file, dpi=300, facecolor="white")
        print(file)
    plt.close(figure)


def benchmark(results, output):
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.55), sharey=True, sharex=True)
    figure.subplots_adjust(left=.12, right=.97, top=.83, bottom=.24, wspace=.22)
    for axis, (dataset, label) in zip(axes, DATASETS, strict=True):
        scores, low, high = [], [], []
        for model in MODELS:
            test = load(results / "E01" / dataset / model / "metrics.json")["test"]
            score = test["metrics"]["macro_f1"]
            left, right = test["participant_bootstrap_ci95"]["macro_f1"]
            scores.append(score)
            low.append(left)
            high.append(right)

        best = max(range(len(MODELS)), key=scores.__getitem__)
        for i, (score, left, right) in enumerate(zip(scores, low, high, strict=True)):
            color = ACCENT if i == best else INK
            axis.hlines(i, left, right, color=color, linewidth=1.5, zorder=2)
            axis.vlines((left, right), i - .09, i + .09, color=color, linewidth=1.2, zorder=2)
            axis.scatter(score, i, color=color, s=26, zorder=3)
        axis.set_title(label, color=INK, fontsize=12, fontweight="bold", loc="left", pad=7)
        axis.set(xlim=(.40, 1.01), xticks=np.arange(.4, 1.01, .15),
                 yticks=range(len(MODELS)), yticklabels=MODELS, ylim=(3.55, -.55))
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="x", color="#D9E4E8", linewidth=.8)
        axis.tick_params(axis="both", length=0, labelsize=9, pad=5)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#A5B8C1")
    figure.supxlabel("Test macro-F1", y=.065, fontsize=10, color=INK)
    save(figure, output, "test_macro_f1_ci95")


def confusion(results, output, dataset, title, model):
    report = load(results / "E05" / dataset / model / "test_errors.json")
    labels = [DISPLAY_LABELS[label] for label in report["labels"]]
    matrix = np.array(report["confusion_matrix_rows_true"])
    figure, axis = plt.subplots(figsize=(4.3, 3.9))
    figure.subplots_adjust(left=.24, right=.97, top=.87, bottom=.23)
    axis.imshow(matrix, cmap="Blues", vmin=0)
    for (row, col), count in np.ndenumerate(matrix):
        color = "white" if count > matrix.max() * .6 else INK
        axis.text(col, row, str(count), ha="center", va="center", color=color, fontsize=10)
    axis.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)),
             yticklabels=labels, xlabel="Predicted activity", ylabel="True activity")
    axis.set_title(f"{title} / {model}", loc="left", color=INK, fontsize=12, fontweight="bold")
    axis.tick_params(axis="x", labelrotation=35, labelsize=8, length=0)
    axis.tick_params(axis="y", labelsize=8, length=0)
    axis.spines[:].set_visible(False)
    save(figure, output, f"confusion_{dataset}_{model.lower()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Experiment root containing E01 and E05")
    parser.add_argument("output", type=Path, help="Figure output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    benchmark(args.results, args.output)
    confusion(args.results, args.output, "uci_har", "UCI HAR", "SVM")
    confusion(args.results, args.output, "wisdm", "WISDM", "RF")


if __name__ == "__main__":
    main()

