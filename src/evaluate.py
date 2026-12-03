"""Evaluate a saved churn model and export metrics and diagnostic plots."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from preprocessing import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/saas_churn_data.csv", help="Evaluation CSV path")
    parser.add_argument("--model", default="models/best_model.joblib", help="Saved model path")
    parser.add_argument("--target", default="churn", help="Name of the target column")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run 'python src/train.py' first."
        )

    X, y = load_dataset(args.data, args.target)
    model = joblib.load(model_path)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    report = classification_report(y, predictions, output_dict=True, zero_division=0)
    metrics = {
        "classification_report": report,
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
    }

    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    ConfusionMatrixDisplay.from_predictions(y, predictions, cmap="Blues")
    plt.title("Churn Prediction - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    false_positive_rate, true_positive_rate, _ = roc_curve(y, probabilities)
    plt.figure()
    plt.plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Churn Prediction - ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()

    print(classification_report(y, predictions, zero_division=0))
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"Evaluation files saved in: {output_dir}/")


if __name__ == "__main__":
    main()
