"""Data loading, leakage-safe preprocessing pipelines, and feature validation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.20
EXPECTED_FEATURE_COUNT = 30

# Original scikit-learn target encoding: 0 = malignant, 1 = benign
TARGET_LABELS: Dict[int, str] = {
    0: "Malignant",
    1: "Benign",
}


def get_feature_names() -> List[str]:
    """Return the 30 breast cancer feature names in their official scikit-learn order."""
    dataset = load_breast_cancer()
    return [str(name) for name in dataset.feature_names]


def load_breast_cancer_dataframe() -> Tuple[pd.DataFrame, List[str], Dict[int, str]]:
    """Load the Breast Cancer Wisconsin dataset into a Pandas DataFrame.

    Returns:
        df: DataFrame with the 30 numerical features and the 'target' column.
        feature_names: Ordered list of the 30 original feature names.
        target_labels: Mapping {0: 'Malignant', 1: 'Benign'}.
    """
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    feature_names = [str(name) for name in dataset.feature_names]

    # Confirm expected target encoding (0: malignant, 1: benign)
    if list(dataset.target_names) != ["malignant", "benign"]:
        raise ValueError(f"Unexpected target names: {dataset.target_names}")

    return df, feature_names, dict(TARGET_LABELS)


def split_features_and_target(
    df: pd.DataFrame,
    feature_names: Sequence[str],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separate features/target and perform a stratified 80/20 train-test split."""
    X = df[list(feature_names)].copy()
    y = df["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_model_pipelines(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Construct Scikit-learn Pipelines so scaling is fitted only on training folds.

    Selected classifiers:
    - Dummy Classifier (baseline): predicts the majority class ('most_frequent').
    - Logistic Regression: linear classifier with StandardScaler.
    - Support Vector Machine (SVM): RBF kernel classifier with StandardScaler and
      probability estimates enabled.
    """
    return {
        "Dummy Classifier": Pipeline(
            steps=[
                ("classifier", DummyClassifier(strategy="most_frequent", random_state=random_state)),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Support Vector Machine": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", probability=True, random_state=random_state)),
            ]
        ),
    }


def validate_features(
    raw_values: Any,
    allow_numeric_strings: bool = False,
) -> pd.DataFrame:
    """Validate 30 ordered numerical feature values and return a 1-row DataFrame.

    Rejects:
    - Non-sequence containers or dicts/strings passed as the whole container
    - Feature counts != 30
    - Missing values (None, empty string, NaN)
    - Non-numeric values (booleans, arbitrary strings, objects, +/-inf)
    """
    if isinstance(raw_values, (str, bytes, dict)) or not isinstance(raw_values, (list, tuple, np.ndarray)):
        raise ValueError("Features must be provided as an ordered list of 30 numerical values.")

    values_list = list(raw_values)
    if len(values_list) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_FEATURE_COUNT} features, but received {len(values_list)}."
        )

    feature_names = get_feature_names()
    cleaned: List[float] = []

    for idx, val in enumerate(values_list):
        feature_label = feature_names[idx]

        if val is None:
            raise ValueError(
                f"Missing value (None) at feature index {idx} ('{feature_label}')."
            )

        if isinstance(val, bool):
            raise ValueError(
                f"Non-numeric boolean value ({val}) at feature index {idx} ('{feature_label}')."
            )

        if isinstance(val, str):
            stripped = val.strip()
            if stripped == "" or stripped.lower() in {"na", "nan", "none", "null", "missing"}:
                raise ValueError(
                    f"Missing or invalid value '{val}' at feature index {idx} ('{feature_label}')."
                )
            if not allow_numeric_strings:
                raise ValueError(
                    f"Non-numeric string value '{val}' at feature index {idx} ('{feature_label}')."
                )
            try:
                num = float(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric value '{val}' at feature index {idx} ('{feature_label}')."
                ) from exc
        elif isinstance(val, (int, float, np.integer, np.floating)):
            num = float(val)
        else:
            raise ValueError(
                f"Unsupported non-numeric type {type(val).__name__} at feature index {idx} ('{feature_label}')."
            )

        if math.isnan(num) or math.isinf(num):
            raise ValueError(
                f"Non-finite value ({val}) at feature index {idx} ('{feature_label}')."
            )

        cleaned.append(num)

    return pd.DataFrame([cleaned], columns=feature_names)

