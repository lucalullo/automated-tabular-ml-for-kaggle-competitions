# Automated Tabular ML for Kaggle Competitions

An applied machine learning workflow comparing three complementary open-source tabular learning libraries created by Luca Lullo: NeuroTabular, CodAdapt and MorphTree. It evaluates model and feature configurations, selects an ensemble and prepares competition predictions.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions)

[Original notebook](automated-tabular-ml-for-kaggle-competitions.ipynb) · [Kaggle](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions) · [Technical report](project-report.pdf)

[![Original project workflow and saved results](project-infographic.png)](project-infographic.png)

## Overview

The notebook compares three models for predicting customer attrition in Kaggle Playground Series S6E12. The saved run from 4 December 2026 uses 699,689 training rows and 299,867 test rows. It compares original and engineered features, tunes NeuroTabular and CodAdapt with Optuna, and evaluates weighted ensembles using out-of-fold (OOF) predictions.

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

The saved S6E12 run used five stratified folds with random state 42. The table reports ROC AUC on pooled out-of-fold predictions.

| Item | Original saved result |
| --- | --- |
| Best single model | Tuned NeuroTabular: 0.833036 OOF ROC AUC |
| Selected ensemble | 70% NeuroTabular, 18% CodAdapt, 12% MorphTree |
| Selected ensemble OOF ROC AUC | 0.833589 |
| Difference vs. best single | +0.000553 |
| Submission shape | 299,867 rows, 2 columns (`id`, `attrition`) |

The ensemble improved OOF ROC AUC by 0.000553 over tuned NeuroTabular on the development data. The notebook records the submission shape and a preview. It reports no leaderboard score.

## Getting started

Open the [original notebook](automated-tabular-ml-for-kaggle-competitions.ipynb) to inspect the saved outputs. To repeat the experiment, open a working copy on [Kaggle](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions) and attach the [S6E12 competition data](https://www.kaggle.com/competitions/playground-series-s6e12). The competition data are distributed separately.

- Check that `train.csv`, `test.csv` and `sample_submission.csv` all resolve to S6E12 under `/kaggle/input`. For local use, change `INPUT_DIR` in the working copy.
- Keep `TARGET = "attrition"`, `TASK = "auto"` and `METRIC = "auto"` for the saved binary classification setup. The notebook uses five evaluation folds and 30 Optuna trials per tuned model.
- The recorded environment used Python 3.13.16, NeuroTabular 2.1.0, CodAdapt 2.2.0, MorphTree 2.2.0 and Optuna 5.0.0. The installation cell upgrades the three model packages. Check their versions and ensure NumPy, pandas, scikit-learn and Optuna are available.
- Run the cells in order. Verify the identifiers, row order and prediction column in `submission.csv` against the competition template before submitting it manually.

### Verification

From the repository root, run the integrity and consistency checks on the archived notebook and saved outputs.

```bash
python -m unittest discover -s tests
```

These checks read the notebook without executing its cells or retraining the models.

## Repository structure

```text
automated-tabular-ml-for-kaggle-competitions/
├── README.md
├── automated-tabular-ml-for-kaggle-competitions.ipynb
├── project-report.pdf
├── project-infographic.png
├── tests/
│   └── test_workflow.py
├── .gitignore
└── LICENSE
```

## Documentation

The [technical report](project-report.pdf) and [infographic](project-infographic.png) describe the saved S6E12 run.

## Limitations

- File discovery takes the first match for each filename. Attaching multiple datasets can mix files from different competitions.
- Feature screening and interaction selection precede cross-validation. Model selection and ensemble weighting reuse development predictions. An independent holdout or nested evaluation would be needed to estimate performance after selection.
- Tuning uses three folds and an unseeded Optuna sampler. Small classes may have too few examples for these folds, and repeat runs can select different configurations.
- Predictions are assigned to template rows by position. A reordered template can pair predictions with the wrong identifiers. For multiclass tasks, check the probability column order against the encoded classes. Without a template, the single target column cannot hold a multiclass probability matrix.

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
