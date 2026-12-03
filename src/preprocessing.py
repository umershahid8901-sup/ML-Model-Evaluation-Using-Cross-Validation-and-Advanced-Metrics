"""Data loading and preprocessing utilities for SaaS churn prediction."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "churn"


def load_dataset(csv_path: str | Path, target_column: str = TARGET_COLUMN):
    """Load a CSV dataset and return features and target.

    Expected target values are 0 (active) and 1 (churned).
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Place saas_churn_data.csv in the data/ folder."
        )

    data = pd.read_csv(csv_path)
    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing. Available columns: {list(data.columns)}"
        )

    data = data.dropna(subset=[target_column]).copy()
    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.empty:
        raise ValueError("The dataset has no feature columns.")
    if y.nunique() < 2:
        raise ValueError("The target must contain at least two classes.")

    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a leakage-safe transformer for numeric and categorical columns."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("No supported numeric or categorical feature columns were found.")

    return ColumnTransformer(transformers=transformers)
