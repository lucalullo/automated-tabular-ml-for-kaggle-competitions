# Automated Tabular ML for Kaggle Competitions

An applied machine learning workflow comparing three complementary open-source tabular learning libraries created by Luca Lullo: NeuroTabular, CodAdapt and MorphTree. It evaluates model and feature configurations, selects an ensemble and prepares competition predictions.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions)

[Original notebook](automated-tabular-ml-for-kaggle-competitions.ipynb) · [Revised notebook](automated-tabular-ml-for-kaggle-competitions-revised.ipynb) · [Kaggle](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions) · [Technical report](project-report.pdf)

[![Original project workflow and saved results](project-infographic.png)](project-infographic.png)

## Overview

The archived experiment uses Kaggle Playground Series S6E12 (699,689 training rows and 299,867 test rows). It compares the libraries within a tabular classification workflow. The original notebook, infographic and report are preserved byte for byte, including the saved execution of 4 December 2026.

A separate revised notebook improves data and submission handling for other competition formats. It contains **no benchmark outputs** and has not been rerun on S6E12.

## Architecture

```text
Competition train/test → inspect + prepare features
    → common cross-validation protocol
    ├─ NeuroTabular
    ├─ CodAdapt
    └─ MorphTree
    → tune selected configurations → compare weighted OOF ensembles
    → selected model paths / ensemble → test predictions → submission.csv
```

## Observed results

These values describe only the original saved S6E12 run, using five-fold stratified ROC AUC with random state 42.

| Item | Original saved result |
| --- | --- |
| Best single model | Tuned NeuroTabular: 0.833036 OOF ROC AUC |
| Selected ensemble | 70% NeuroTabular, 18% CodAdapt, 12% MorphTree |
| Selected ensemble OOF ROC AUC | 0.833589 |
| Difference vs. best single | +0.000553 |
| Submission shape | 299,867 rows, 2 columns (`id`, `attrition`) |

Feature selection, tuning and ensemble weights reuse development predictions. These figures are not independent test or leaderboard scores, and must not be attributed to the revised workflow.

## Revised workflow

The original ran successfully for its specific S6E12 dataset. Synthetic checks exposed limitations in other scenarios, so the revised notebook addresses them separately:

- Select train, test and optional sample files from a single explicit or uniquely discoverable dataset directory. Reject ambiguous discovery, malformed headers, incompatible schemas and duplicate identifiers.
- Build folds after removing missing targets; reduce fold counts to match the available rows per class and reject insufficient data. Preserve each class in tuning subsets and seed the Optuna sampler.
- Fit constant-column removal and numerical interactions within each training fold before transforming validation data. Check that each row receives exactly one OOF prediction.
- Validate task/metric compatibility, prediction shapes, finite values and estimator class order. Models must expose `classes_` for classification.
- Align sample submissions to test identifiers, including composite identifiers. Decode class labels for accuracy-style submissions, handle multiclass probability columns by class mapping, and reject ambiguous or invalid formats. ID-less template alignment requires explicit opt-in.

### Verification

The included **22 synthetic regression tests** passed locally using Python 3.12, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. Tests execute the actual helper functions from the revised notebook and use small reference estimators for classification and regression OOF checks. They do not train NeuroTabular, CodAdapt or MorphTree, run Optuna or reproduce the competition score.

```bash
python -m pip install numpy pandas scikit-learn
python -m unittest discover -s tests -v
```

## Getting started

For the historical execution, open the [original notebook](automated-tabular-ml-for-kaggle-competitions.ipynb) or its [Kaggle version](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions).

For a new experiment, open the [revised notebook](automated-tabular-ml-for-kaggle-competitions-revised.ipynb) in Kaggle or Jupyter. Attach the [S6E12 competition data](https://www.kaggle.com/competitions/playground-series-s6e12), or another appropriate competition dataset. No competition data is included in this repository.

- Set `DATASET_DIR`, `TARGET` and `ID_COLUMNS` in the configuration cell. The default configuration targets S6E12. Set `DATASET_DIR = None` only for unambiguous single-directory discovery.
- Override `TASK` and `METRIC` where automatic detection would be ambiguous, especially integer-valued regression targets. Configure `SUBMISSION_MODE` according to competition rules. For multiclass probability columns, use class-named columns or supply `PROBABILITY_COLUMNS` in label-encoder order.
- The revised installation cell requests the recorded model versions NeuroTabular 2.1.0, CodAdapt 2.2.0, MorphTree 2.2.0 and Optuna 5.0.0. The historical environment reported Python 3.13.16. Transitive dependencies are not locked; verify compatible versions before training. Local use requires adapting the Kaggle paths.
- Run all cells in a fresh kernel. Inspect the resulting `submission.csv` against the competition schema before submitting it. The notebook never submits to Kaggle automatically.

## Repository structure

```text
automated-tabular-ml-for-kaggle-competitions/
├── README.md
├── automated-tabular-ml-for-kaggle-competitions.ipynb
├── automated-tabular-ml-for-kaggle-competitions-revised.ipynb
├── project-report.pdf
├── project-infographic.png
├── tests/
│   └── test_workflow.py
├── .gitignore
└── LICENSE
```

The [report](project-report.pdf) and [infographic](project-infographic.png) document the original experiment, not the unexecuted revision. The original notebook remains available with its saved outputs.

## Limitations

- The revised notebook has not been run with the three target libraries and Optuna on S6E12. A new complete Kaggle run is needed to verify their runtime integration and obtain any new metrics.
- Feature/model selection, tuned configurations and ensemble weights reuse development predictions, so even revised OOF estimates are not independent assessments of the entire search. An untouched holdout or nested validation is required for such claims.
- The workflow assumes row-level observations appropriate for random or stratified folds. Temporal or grouped problems require a different splitting strategy. It cannot infer competition-specific semantics or guarantees from CSV files alone.
- The original result establishes neither a leaderboard position nor general superiority of the three-library ensemble.

## Related projects

- [NeuroTabular](https://github.com/lucalullo/neuro-tabular)
- [CodAdapt](https://github.com/lucalullo/codadapt)
- [MorphTree](https://github.com/lucalullo/morph-tree)
- [Building Agentic AutoML](https://github.com/lucalullo/building-agentic-automl)

## License

Released under the [MIT License](LICENSE). Third-party libraries and competition data retain their own terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
