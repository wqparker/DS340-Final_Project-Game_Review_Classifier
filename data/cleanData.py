# preprocessing_pipeline.py
from __future__ import annotations
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def basic_clean(
    df: pd.DataFrame,
    target: str,
    drop_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Minimal, safe cleaning:
      - drop duplicate rows
      - drop user-specified junk columns
      - drop columns that are entirely empty
      - drop rows with missing target
    """
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    df = df.drop_duplicates()

    # drop all-null columns
    all_null = [c for c in df.columns if df[c].isna().all()]
    if all_null:
        df = df.drop(columns=all_null)

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")

    # remove rows with missing target
    df = df[~df[target].isna()].copy()

    return df


def infer_feature_lists(
    df: pd.DataFrame,
    target: str,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None
) -> Tuple[List[str], List[str]]:
    """
    Infer numeric/categorical columns if not provided.
    Excludes the target column from features automatically.
    """
    cols = [c for c in df.columns if c != target]

    if numeric_features is None:
        numeric_features = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]

    if categorical_features is None:
        categorical_features = [
            c for c in cols
            if (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_categorical_dtype(df[c]))
        ]

    # Safety: remove any overlaps / target leakage
    numeric_features = [c for c in numeric_features if c != target]
    categorical_features = [c for c in categorical_features if c != target and c not in numeric_features]

    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    scale_numeric: bool = True
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - imputes numeric with median (+ optional scaling)
      - imputes categorical with most_frequent + OneHotEncoder (ignore unknowns)
    """
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    numeric_pipe = Pipeline(steps=numeric_steps)

    categorical_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features)
        ],
        remainder="drop",  # keep it strict & reproducible
        sparse_threshold=0.3,  # keep output sparse when many OHE columns
    )
    return preprocessor


def make_dataset_and_preprocessor(
    df: pd.DataFrame,
    target: str,
    drop_cols: Optional[List[str]] = None,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_numeric: bool = True
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, ColumnTransformer]:
    """
    Full Phase-1 prep:
      - clean df
      - infer (or use provided) feature lists
      - build preprocessor
      - split into train/test
    Returns: X_train, y_train, X_test, y_test, preprocessor
    """
    df = basic_clean(df, target=target, drop_cols=drop_cols)
    num_feats, cat_feats = infer_feature_lists(df, target, numeric_features, categorical_features)
    if len(num_feats) + len(cat_feats) == 0:
        raise ValueError("No features found after cleaning/inference. "
                         "Provide numeric_features/categorical_features explicitly.")

    preprocessor = build_preprocessor(num_feats, cat_feats, scale_numeric=scale_numeric)

    X = df[num_feats + cat_feats]
    y = df[target].astype(float)  # ensure numeric target for regression

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, y_train, X_test, y_test, preprocessor


def make_model_pipeline(
    model,
    preprocessor: ColumnTransformer
) -> Pipeline:
    """
    Attach any sklearn regressor to the shared preprocessor.
    Example model: LinearRegression(), DecisionTreeRegressor(), RandomForestRegressor(), MLPRegressor(), etc.
    """
    return Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])


def evaluate_regression(y_true, y_pred):
    """
    Compute MAE, RMSE, R^2 (works on old/new sklearn).
    """
    mae = mean_absolute_error(y_true, y_pred)
    # Newer sklearn supports squared=False; older does not.
    try:
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        rmse = mean_squared_error(y_true, y_pred) ** 0.5  # manual sqrt for older versions
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}
