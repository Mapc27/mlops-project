"""Построение препроцессора признаков."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(params: dict[str, Any]) -> ColumnTransformer:
    """Собирает ColumnTransformer для numeric, categorical и binary признаков."""
    features = params["features"]
    numeric_cols = list(features["numeric"])
    categorical_cols = list(features["categorical"])
    binary_cols = list(features["binary"])

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_cols),
            ("categorical", categorical_pipe, categorical_cols),
            ("binary", "passthrough", binary_cols),
        ],
        remainder="drop",
    )
