# SaaS Customer Churn Prediction & Model Evaluation

A modular machine learning project that predicts customer churn for a SaaS business and compares classification models using stratified cross-validation and advanced evaluation metrics.

## Features

- Data preprocessing for numeric and categorical features
- Missing-value imputation and one-hot encoding
- Stratified K-Fold cross-validation
- Comparison of Logistic Regression and Random Forest
- Accuracy, precision, recall, F1-score, and ROC-AUC
- Holdout test evaluation
- Confusion matrix and ROC curve visualizations
- Reusable Python modules

## Project structure

```text
.
├── data/
│   └── README.md
├── models/                 # Created after training
│   └── best_model.joblib
├── results/                # Created after running scripts
│   ├── cv_metrics.json
│   ├── evaluation_report.json
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Dataset

Place the dataset at `data/saas_churn_data.csv`. The expected target column is `churn`:

| Column | Expected type | Meaning |
|---|---|---|
| `logins_per_week` | Numeric | Weekly logins |
| `time_spent_hours` | Numeric | Time spent using the service |
| `support_tickets` | Numeric | Support tickets submitted |
| `subscription_plan` | Categorical | Customer plan |
| `payment_history` | Categorical | Payment history |
| `churn` | Binary target | 0 = active, 1 = churned |

The dataset is not included in this repository. Add an appropriately licensed, anonymized CSV before running the scripts. Do not commit private customer information.

## Installation

Python 3.9 or newer is recommended.

```bash
git clone https://github.com/umershahid8901-sup/ML-Model-Evaluation-Using-Cross-Validation-and-Advanced-Metrics.git
cd ML-Model-Evaluation-Using-Cross-Validation-and-Advanced-Metrics
pip install -r requirements.txt
```

## Train and compare models

Run from the repository root:

```bash
python src/train.py
```

The training script creates a stratified holdout split, compares both models using the requested number of cross-validation folds (5 by default), selects the model with the best mean cross-validation F1-score, fits it on the training split, and evaluates it on the holdout split.

Optional arguments:

```bash
python src/train.py --data data/saas_churn_data.csv --target churn --folds 5 --test-size 0.2
```

Training creates:

- `models/best_model.joblib` — selected fitted pipeline
- `results/cv_metrics.json` — cross-validation and holdout metrics

## Evaluate a saved model

To evaluate the saved model on a separate labelled CSV:

```bash
python src/evaluate.py --data path/to/held_out_data.csv
```

The evaluation CSV must contain the same feature columns and the `churn` target. The script writes a classification report, confusion matrix, and ROC curve into `results/`. Use data that was not used for fitting when you want an independent evaluation.

## Metrics

- **Accuracy:** overall proportion of correct predictions
- **Precision:** proportion of predicted churners that actually churned
- **Recall:** proportion of actual churners correctly identified
- **F1-score:** harmonic mean of precision and recall
- **ROC-AUC:** ability to distinguish the two classes across thresholds

Metrics depend on the dataset and split; no performance score is guaranteed in advance.

## Credits

This project was developed as part of the Ezitech Community Internship Program.
