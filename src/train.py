"""Train and compare churn classifiers using stratified cross-validation."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor, load_dataset


def build_models(preprocessor):
    """Return candidate models with preprocessing kept inside each CV fold."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessing", preprocessor),
                ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessing", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/saas_churn_data.csv", help="Input CSV path")
    parser.add_argument("--target", default="churn", help="Name of the target column")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction")
    args = parser.parse_args()

    if args.folds < 2:
        parser.error("--folds must be at least 2")

    X, y = load_dataset(args.data, args.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    models = build_models(preprocessor)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results = {}
    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )
        results[name] = {
            metric: float(scores[f"test_{metric}"].mean())
            for metric in scoring
        }
        results[name]["f1_std"] = float(scores["test_f1"].std())
        print(f"{name}: " + ", ".join(
            f"{metric}={results[name][metric]:.3f}" for metric in scoring
        ))

    best_name = max(results, key=lambda name: results[name]["f1"])
    best_model = models[best_name]
    best_model.fit(X_train, y_train)

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]
    holdout_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    model_path = Path("models/best_model.joblib")
    results_path = Path("results/cv_metrics.json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)

    report = {
        "selected_model": best_name,
        "cross_validation": results,
        "holdout_test": holdout_metrics,
        "folds": args.folds,
        "random_state": 42,
    }
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSelected model: {best_name}")
    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {results_path}")


if __name__ == "__main__":
    main()
