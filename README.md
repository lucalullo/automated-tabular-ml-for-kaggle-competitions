# Automated Tabular ML for Kaggle Competitions

An applied machine learning notebook that compares and optimizes three complementary open-source tabular learning libraries created by Luca Lullo: NeuroTabular, CodAdapt and MorphTree. The workflow evaluates model and feature configurations, selects an ensemble and prepares predictions for a Kaggle competition submission.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/automated-tabular-ml-for-kaggle-competitions) · [Technical report](project-report.pdf)

[![Project workflow and results](project-infographic.png)](project-infographic.png)

## Overview

The saved experiment uses the Kaggle Playground Series S6E12 attrition dataset (699,689 training rows and 299,867 test rows). It is an applied companion to the educational Building projects, illustrating how the libraries can be evaluated within a common tabular competition workflow. Unlike the educational series, it contains one complete notebook rather than progressive versions.

## Current capabilities

- Inspect the binary classification task and prepare tabular inputs.
- Compare NeuroTabular, CodAdapt and MorphTree with a common five-fold stratified ROC AUC protocol.
- Optimize selected configurations, compare out-of-fold predictions and evaluate weighted combinations.
- Select a predictive workflow and produce a submission preview.

## Architecture

The workflow or conceptual map is summarized below.

```text
Competition train/test → inspect + prepare features
    → 5-fold stratified cross-validation (ROC AUC; random state 42)
    ├─ NeuroTabular
    ├─ CodAdapt
    └─ MorphTree
    → tuned model outputs → compare weighted OOF ensembles
    → selected model paths / ensemble → test predictions → submission.csv
```

## Notebook guide

- [Original notebook](automated-tabular-ml-for-kaggle-competitions.ipynb) - complete archived experiment, including its saved outputs.

## Observed results

| Item | Saved result |
| --- | --- |
| Best single model | Tuned NeuroTabular: 0.833036 OOF ROC AUC |
| Selected ensemble | 70% NeuroTabular, 18% CodAdapt, 12% MorphTree |
| Selected ensemble OOF ROC AUC | 0.833589 |
| Difference vs. best single | +0.000553 |

Feature selection, tuning and ensemble weights reuse development predictions. These figures are from the saved run, not an independent score or leaderboard result.

## Getting started

### Requirements

Python 3, Jupyter, NumPy, pandas, scikit-learn, Optuna, NeuroTabular, CodAdapt and MorphTree. The saved environment reported Python 3.13.16, NeuroTabular 2.1.0, CodAdapt 2.2.0, MorphTree 2.2.0 and Optuna 5.0.0; the notebook installs available package versions rather than a locked environment.

Install the main dependencies in a suitable Python environment if running locally. The requirements are indicative, not a version lock.

```bash
pip install jupyter numpy pandas scikit-learn optuna neurotabular codadapt morphtree
```

### Data and execution

Open the [Kaggle Playground Series S6E12 competition](https://www.kaggle.com/competitions/playground-series-s6e12) and attach the required data in the Kaggle notebook. The competition files are not redistributed.

For the hosted environment, open the Kaggle notebook linked above and attach any required inputs. For local study, clone or download the repository and start Jupyter in the project directory:

```bash
jupyter notebook
```

For example, open:

```text
automated-tabular-ml-for-kaggle-competitions.ipynb
```

Read the cells in order. If local paths, dependencies or runtime settings need adjustment for execution, work on a separate copy of the notebook; keep the original export intact.

## Repository structure

The standalone project uses a compact structure.

```text
automated-tabular-ml-for-kaggle-competitions/
├── README.md
├── project-report.pdf
├── project-infographic.png
└── automated-tabular-ml-for-kaggle-competitions.ipynb
```

## Documentation

- [Project report](project-report.pdf) - technical explanation, evidence and interpretation.
- [Project infographic](project-infographic.png) - visual overview of the workflow.
- The report and figure interpret the original saved outputs (4 December 2026), not a newly executed experiment.

## Limitations

- Selection and weighting reuse overlapping development data, so the OOF estimate is not an independent assessment of the complete search.
- The Optuna sampler is not explicitly seeded, and package versions may change; a future run may differ.
- The saved example provides no independently verified leaderboard or broad benchmark comparison.

## Project status

The applied notebook is complete as an archived experiment. The supplied Kaggle notebook exports are preserved byte-for-byte; code, metadata and outputs have not been edited or rerun.

## Related projects

- [NeuroTabular library](https://github.com/lucalullo/neuro-tabular)
- [CodAdapt library](https://github.com/lucalullo/codadapt)
- [MorphTree library](https://github.com/lucalullo/morph-tree)
- [Building Agentic AutoML](https://www.kaggle.com/code/lucalullo/building-agentic-automl)

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
