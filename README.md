# Human Activity Recognition with Smartphone Sensors

Can a smartphone recognize activities from people it has never seen? This project compares four classical classifiers on UCI HAR and WISDM, measuring recognition performance, prediction cost, and probability quality.

EC503 Team 3 project by Xiaochi Cai and Richard Kalich.

**Reproduce the experiments:** [Set up Python](#environment), [download the datasets](#data), then run `python run_experiments.py`. See [Reproducibility](#reproducibility) for the full command and options.

## Results at a glance

![Test macro-F1 for four classifiers on held-out UCI HAR and WISDM participants with 95% confidence intervals](docs/test_macro_f1_ci95.png)

Points show test macro-F1. Bars show 95% intervals from 2,000 participant-level bootstrap resamples. Green marks the highest observed score in each dataset.

- **Recognition on new users.** RBF SVM reached 95.8% macro-F1 on UCI HAR and random forest reached 67.9% on WISDM. On both datasets, the paired 95% interval for the gap between the top two models included zero.
- **Prediction cost.** On UCI HAR, logistic regression and RBF SVM scored within 0.8 percentage points of each other. Their measured prediction times were 8.6 and 484.7 microseconds per window, respectively, on the same single-threaded CPU benchmark.
- **Why the split matters.** On WISDM, the same RBF SVM settings scored 76.88% with random-window validation and 66.05% with participant-grouped validation. The shared test on eight unseen participants scored 65.68% macro-F1.

## Environment

The experiments were run with 64-bit Python 3.12.8. From the repository root, create a virtual environment and install the pinned dependencies.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

## Data

Download [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones) and the [Fordham WISDM Activity Prediction Dataset v1.1](https://www.cis.fordham.edu/wisdm/dataset.php). Extract the outer UCI download and then the inner `UCI HAR Dataset.zip`. Under **Activity Prediction** on the WISDM page, extract the v1.1 download and use `WISDM_ar_v1.1_transformed.arff`. Arrange them under a data root as follows:

```text
datasets/
├── HAR/
│   └── UCI HAR Dataset/
│       ├── activity_labels.txt
│       ├── features.txt
│       ├── train/    # X_train.txt, y_train.txt, subject_train.txt
│       └── test/     # X_test.txt, y_test.txt, subject_test.txt
└── WISDM/
    └── WISDM_ar_v1.1_transformed.arff
```

The default data root is a sibling directory named `datasets`. Both datasets are required by the shared loader, including when running one dataset with `--datasets`. For another location, pass `--data-root "/path/to/datasets"`. See [reference data fingerprints](docs/data_sha256.txt) for the exact project inputs. The published WISDM description lists 5,424 transformed examples. The project input contains 5,418 windows and missing feature values. The UCI inputs and the WISDM ARFF retrieved from the official downloads matched the reference fingerprints. The loader rejects inputs whose partition sizes differ from the project inputs.

## Reproducibility

Install the pinned dependencies and run the full benchmark from the repository root:

```bash
python -m pip install -r requirements.txt
python run_experiments.py
```

The default run writes E01–E07 to `results/` and uses strict participant-grouped SVM calibration. The shared benchmark fit produces the performance, timing, and class-level outputs together. The runner then runs confidence, learning curves, PCA, and nested validation in the required order. Progress and failures appear in the console, and run manifests are saved under `results/runs/`.

To run a subset or save into a different directory:

```bash
python run_experiments.py --experiments E03 E06
python run_experiments.py --experiments E07 --datasets wisdm --models GNB --output results/smoke
```

When a selected experiment needs benchmark outputs, the runner reuses the corresponding files in the output directory or generates missing prerequisites first. Use a fresh output directory for an independent reproduction. PCA runs on UCI HAR only.

### Generate report figures

Run these commands after the experiments finish. The plotting scripts read the saved metric summaries and reliability bins. The values in the figures come from the run artifacts.

```bash
python plot_report_figures.py results results/figures
python plot_reliability.py results/E07 results/figures/e07_reliability.png
python plot_learning.py results/E02 results/figures/learning_curves.png
```

`plot_report_figures.py` writes PDF and PNG versions of the test macro-F1 plot with 95% intervals and the UCI HAR SVM and WISDM RF confusion matrices. The interval plot reads the participant-bootstrap limits stored in E01. Confusion-matrix cells are the raw counts stored in E05. The reliability and learning curve commands use the saved E07 bins and E02 scores, respectively.

### Supplementary split comparisons

These scripts use the default sibling `datasets/` layout. Run the main benchmark into the default `results/` directory before running the random-window comparison, which reads E01's selected settings and baseline scores.

```bash
python compare_window_split.py
python compare_unseen_tuning.py
```

The first script compares a single stratified random split of windows with the participant holdout at matched test sizes. The second compares grouped and random-window hyperparameter selection on WISDM, then evaluates both fits on the **same eight unseen participants**.

## Repository layout

| Path | Purpose |
| --- | --- |
| `run_experiments.py` | Dataset loading, preprocessing, grouped tuning, model fitting, evaluation, and run manifests |
| `confidence.py` | Class probabilities, group-aware SVM calibration, and reliability statistics |
| `plot_report_figures.py` | Test macro-F1 intervals and confusion matrices for the report |
| `plot_learning.py`, `plot_reliability.py` | Figures from saved experiment results |
| `compare_window_split.py`, `compare_unseen_tuning.py` | Supplementary splitting and tuning comparisons |
| `requirements.txt` | Pinned experiment dependencies |
| `docs/data_sha256.txt` | Fingerprints for the exact input files |

Generated `results/` contains machine-readable metrics, per-window predictions, split and tuning details, and run manifests. E01 is the main benchmark. E02 varies training-window counts. E03 evaluates PCA. E04 records timings, E05 class-level errors, E06 nested grouped validation, and E07 probability quality and reliability.

## Evaluation protocol

UCI HAR uses its official participant split. WISDM holds out participants 11, 12, 13, 18, 25, 28, 30, and 35. Development folds use three-way GroupKFold. Median imputation, scaling and any PCA are fitted on the training partition of each fold. We select hyperparameters by mean validation macro-F1, then refit on the full development set. Hard classification results include participant-cluster bootstrap intervals from 2,000 resamples. The SVM probability experiment uses fold-specific tuning to keep calibration participants out of the corresponding estimator's tuning and fit. Absolute timing varies with hardware and system load.

## Reference results

These are the original E01 test macro-F1 scores, rounded to two decimals. Per-window predictions and detailed results are generated by the runner.

| Model | UCI HAR | WISDM |
| --- | ---: | ---: |
| LR | 95.01% | 63.08% |
| SVM | 95.79% | 65.68% |
| RF | 92.55% | 67.87% |
| GNB | 80.60% | 59.65% |

## Contributions

- **Xiaochi Cai** led the logistic regression and RBF SVM experiments, the UCI HAR pipeline, and the PCA analysis.
- **Richard Kalich** led the random forest and Gaussian naive Bayes experiments and WISDM data preparation.

## Data references

- Davide Anguita et al. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN.
- Jennifer R. Kwapisz, Gary M. Weiss, and Samuel A. Moore (2010). *Activity Recognition using Cell Phone Accelerometers*. SensorKDD.

