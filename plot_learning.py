"""Render E02 learning curves and export their aggregate data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DATASETS = {"uci_har": "UCI HAR", "wisdm": "WISDM"}
MODELS = {
    "LR": ("#155eaa", "o", "-"),
    "SVM": ("#ab3725", "s", "--"),
    "RF": ("#17765e", "^", "-."),
    "GNB": ("#79539c", "D", ":"),
}
SEEDS = range(503, 508)
PERCENTS = (10, 25, 50, 75, 100)


def summarize(root):
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for percent in PERCENTS:
                observed = [
                    json.loads((root / dataset / str(seed) / str(percent) / model / "metrics.json")
                               .read_text(encoding="utf-8"))
                    for seed in SEEDS
                ]
                counts = {row["n_train"] for row in observed}
                if len(counts) != 1:
                    raise ValueError(f"Inconsistent subset sizes for {dataset}, {model}, {percent}")
                values = [row["metrics"]["macro_f1"] for row in observed]
                rows.append({
                    "dataset": dataset, "model": model, "training_percent": percent,
                    "training_windows": counts.pop(), "n_seeds": len(values),
                    "mean_test_macro_f1": mean(values), "sample_sd_test_macro_f1": stdev(values),
                })
    return rows


def render(rows, output):
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.labelcolor": "#263544", "text.color": "#172638", "xtick.color": "#344758",
        "ytick.color": "#344758",
    }):
        figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
        for panel, (dataset, title) in zip(axes, DATASETS.items()):
            all_dataset = [row for row in rows if row["dataset"] == dataset]
            for name, (color, marker, line) in MODELS.items():
                model = [row for row in all_dataset if row["model"] == name]
                panel.errorbar(
                    [row["training_percent"] for row in model],
                    [row["mean_test_macro_f1"] for row in model],
                    yerr=[row["sample_sd_test_macro_f1"] for row in model],
                    label="RBF SVM" if name == "SVM" else name,
                    color=color, marker=marker, linestyle=line, lw=1.6, ms=4.2, capsize=2.6,
                )
            y_min = min(row["mean_test_macro_f1"] - row["sample_sd_test_macro_f1"]
                        for row in all_dataset)
            y_max = max(row["mean_test_macro_f1"] + row["sample_sd_test_macro_f1"]
                        for row in all_dataset)
            panel.set_ylim(max(0, y_min - 0.025), min(1, y_max + 0.025))
            panel.set_title(title, loc="left", pad=8)
            panel.grid(axis="y", color="#dce6ec", linewidth=0.7)
            panel.set_xticks(PERCENTS)
            panel.xaxis.set_major_formatter(PercentFormatter(xmax=100))
            panel.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            panel.set_xlabel("Development windows retained")
        axes[0].set_ylabel("Held-out test macro-F1")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncols=4, frameon=False,
                      bbox_to_anchor=(0.5, 0.985))
        figure.text(0.05, 0.035, "Mean ± sample SD across five subset seeds. Vertical scales differ between panels.",
                    ha="left", va="bottom", fontsize=8.5, color="#344758")
        figure.subplots_adjust(left=0.09, right=0.98, top=0.79, bottom=0.21, wspace=0.27)
        figure.savefig(output, dpi=230, facecolor="white")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path, help="Path to the run's E02 directory")
    parser.add_argument("output", type=Path, help="Destination PNG or PDF path")
    args = parser.parse_args()
    rows = summarize(args.result_root)
    summary = args.output.with_suffix(".csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(rows, args.output)


if __name__ == "__main__":
    main()
