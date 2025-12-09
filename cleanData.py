# cleanData.py
from __future__ import annotations
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =============================================================================
# MAIN DATA LOADING FUNCTION
# =============================================================================
# SHOULD ADD ANOTHER OPTIONAL PARAMETER TO PRINT ALL THE DEBUG INFO I THINK
def get_data_and_pipeline(
    filepath='games-data.csv',
    feature_level='medium',
    test_size=0.2,
    random_state=42,
    scale_numeric=True,
    print_debug=False
):
    """
    Load data, apply feature engineering, and create train/test split with preprocessor.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    feature_level : str
        Level of feature engineering: 'none', 'medium', or 'high'
        - 'none': Raw features with minimal processing/cleaning
        - 'medium': Developer grouping + primary genre extraction
        - 'high': Medium + developer statistics (avg score, game count, std)
    test_size : float
        Proportion of data for test set
    random_state : int
        Random seed for reproducibility
    scale_numeric : bool
        Whether to scale numeric features (False for tree models, True for linear/MLP)
    
    Returns:
    --------
    X_train, y_train, X_test, y_test, preprocessor
    """
    
    # =========================================================================
    # LOAD AND CLEAN DATA (BEFORE FEATURE ENGINEERING)
    # =========================================================================
    df = pd.read_csv(filepath)
    
    # Standardize column names
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[^0-9a-z]+", "_", regex=True)
                  .str.strip("_")
    )
    
    
    
    # Drop duplicates (before any column removal)
    initial_len = len(df)
    df = df.drop_duplicates()
    duplicates_dropped = initial_len - len(df)
    
    
    # Drop rows with 'tbd' user_score immediately
    if "user_score" in df.columns:
        tbd_count = (df["user_score"] == 'tbd').sum()
        if tbd_count > 0:
            df = df[df["user_score"] != 'tbd'].copy()
    
    # Convert remaining values to numeric
    if "user_score" in df.columns:
        df["user_score"] = pd.to_numeric(df["user_score"], errors="coerce")
    
    # Extract release year (unparseable dates become NaN, dropped in Step 6)
    if "r_date" in df.columns:
        df["release_year"] = pd.to_datetime(df["r_date"], errors="coerce").dt.year
    
    # Ensure all required columns are numeric
    for col in ["score", "user_score", "critics", "users", "release_year"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Drop rows with missing values in base features
    base_features = ['score', 'user_score', 'critics', 'users', 'release_year', 
                     'platform', 'genre', 'developer', 'players']
    base_features = [f for f in base_features if f in df.columns]
    
    before_missing = len(df)
    df = df.dropna(subset=base_features).copy()
    missing_dropped = before_missing - len(df)
    
    
    total_dropped = initial_len - len(df)
    
    # load and clean debug prints
    if print_debug:
        print(f"Raw dataset loaded: {len(df)} games")
        if duplicates_dropped > 0:
            print(f"  Dropped {duplicates_dropped} duplicate rows")
        if missing_dropped > 0:
            print(f"  Dropped {missing_dropped} rows with missing values in base features")
        print(f"\nClean dataset: {len(df)} games (dropped {total_dropped} total rows, {total_dropped/initial_len*100:.2f}%)")
        print(f"Feature engineering level: {feature_level.upper()}")
    
    # =========================================================================
    # FEATURE ENGINEERING (level-dependent)
    # =========================================================================
    
    if feature_level == 'none':
        numeric_features = ['user_score', 'critics', 'users', 'release_year']
        categorical_features = ['platform', 'genre', 'developer', 'players']
        drop_cols = ['name', 'r_date']
        if 'unnamed_0' in df.columns:
            drop_cols.append('unnamed_0')
        
        if print_debug:
            print("\n=== NONE Level ===")
            print("Using raw features with minimal processing")
            print(f"Numeric features: {numeric_features}")
            print(f"Categorical features: {categorical_features}")
    
    elif feature_level == 'medium':
        # Developer grouping (reduce cardinality)
        developer_counts = df['developer'].value_counts()
        top_developers = developer_counts[developer_counts >= 20].index
        df['developer_grouped'] = df['developer'].apply(
            lambda x: x if x in top_developers else 'other'
        )
        
        # Primary genre extraction
        df['primary_genre'] = df['genre'].str.split(',').str[0]
        
        numeric_features = ['user_score', 'critics', 'users', 'release_year']
        categorical_features = ['platform', 'developer_grouped', 'primary_genre', 'players']
        drop_cols = ['name', 'r_date', 'genre', 'developer']
        if 'unnamed_0' in df.columns:
            drop_cols.append('unnamed_0')
        
        if print_debug:
            print("\n=== MEDIUM Level ===")
            print(f"Developer grouping: {df['developer'].nunique()} → {df['developer_grouped'].nunique()} categories")
            print(f"Primary genres: {df['primary_genre'].nunique()} categories")
            print(f"Numeric features: {numeric_features}")
            print(f"Categorical features: {categorical_features}")
    
    elif feature_level == 'high':
        # Developer grouping (same as MEDIUM)
        developer_counts = df['developer'].value_counts()
        top_developers = developer_counts[developer_counts >= 20].index
        df['developer_grouped'] = df['developer'].apply(
            lambda x: x if x in top_developers else 'other'
        )
        
        # Primary genre extraction
        df['primary_genre'] = df['genre'].str.split(',').str[0]
        
        # For 'high', we SPLIT FIRST to avoid data leakage
        # Then calculate developer stats from TRAINING data only
        
        
        # Prepare columns to drop (but keep developer for stats calculation temporarily)
        drop_cols_temp = ['name', 'r_date', 'genre']
        if 'unnamed_0' in df.columns:
            drop_cols_temp.append('unnamed_0')
        
        # Drop only the columns we don't need
        df_clean = df.drop(columns=[col for col in drop_cols_temp if col in df.columns], errors='ignore')
        
        # Split BEFORE calculating developer stats
        train_df, test_df = train_test_split(
            df_clean, test_size=test_size, random_state=random_state
        )
        
        
        
        # Calculate developer stats from TRAINING data only
        train_dev_stats = train_df.groupby('developer').agg({
            'score': ['mean', 'count', 'std']
        }).reset_index()
        train_dev_stats.columns = ['developer', 'dev_avg_score', 'dev_game_count', 'dev_score_std']
        
        # Fill NaN std (developers with only 1 game in training set)
        train_dev_stats['dev_score_std'] = train_dev_stats['dev_score_std'].fillna(0)
        
        
        
        # Merge training stats to BOTH train and test
        train_df = train_df.merge(train_dev_stats, on='developer', how='left')
        test_df = test_df.merge(train_dev_stats, on='developer', how='left')
        
        # Handle developers in test set not seen in training
        # Fill with global training mean
        global_mean = train_df['dev_avg_score'].mean()
        train_df['dev_avg_score'] = train_df['dev_avg_score'].fillna(global_mean)
        train_df['dev_game_count'] = train_df['dev_game_count'].fillna(1)
        train_df['dev_score_std'] = train_df['dev_score_std'].fillna(0)
        
        test_df['dev_avg_score'] = test_df['dev_avg_score'].fillna(global_mean)
        test_df['dev_game_count'] = test_df['dev_game_count'].fillna(1)
        test_df['dev_score_std'] = test_df['dev_score_std'].fillna(0)
        
        # Now drop the original developer column
        train_df = train_df.drop(columns=['developer'])
        test_df = test_df.drop(columns=['developer'])
        
        # Define features
        numeric_features = [
            'user_score', 'critics', 'users', 'release_year',
            'dev_avg_score', 'dev_game_count', 'dev_score_std'
        ]
        categorical_features = ['platform', 'primary_genre', 'players', 'developer_grouped']
        
        
        
        # Build preprocessor
        preprocessor = build_preprocessor(numeric_features, categorical_features, scale_numeric=scale_numeric)
        
        # Separate features and target
        X_train = train_df[numeric_features + categorical_features]
        y_train = train_df['score'].astype(float)
        X_test = test_df[numeric_features + categorical_features]
        y_test = test_df['score'].astype(float)
        
        

        if print_debug:
            print("\n=== HIGH Level ===")
            print("Using train/test split BEFORE calculating developer statistics (prevents leakage)")
            print(f"Split data: {len(train_df)} train, {len(test_df)} test")
            print(f"Calculated stats from {len(train_dev_stats)} developers in training set")
            print(f"Developer stats features: dev_avg_score, dev_game_count, dev_score_std")
            print(f"Developer grouping: {df['developer'].nunique()} original → {df['developer_grouped'].nunique()} grouped categories")
            print(f"Primary genres: {df['primary_genre'].nunique()} categories")
            print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
            print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
            print(f"\n=== Data Split ===")
            print(f"Training: {len(X_train)} samples ({len(X_train)/(len(X_train)+len(X_test)):.1%})")
            print(f"Test: {len(X_test)} samples ({len(X_test)/(len(X_train)+len(X_test)):.1%})")
            print(f"Total features: {len(numeric_features)} numeric + {len(categorical_features)} categorical")
        
        return X_train, y_train, X_test, y_test, preprocessor
    
    else:
        raise ValueError(f"Invalid feature_level: '{feature_level}'. Must be 'none', 'medium', or 'high'")
    
    # =========================================================================
    # CREATE PREPROCESSOR AND SPLIT DATA (for 'none' and 'medium' levels)
    # =========================================================================
    
    X_train, y_train, X_test, y_test, preprocessor = make_dataset_and_preprocessor(
        df=df,
        target='score',
        drop_cols=drop_cols,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        test_size=test_size,
        random_state=random_state,
        scale_numeric=scale_numeric,
        drop_missing=False 
    )
    
    if print_debug:
        print(f"\n=== Data Split ===")
        print(f"Training: {len(X_train)} samples ({len(X_train)/(len(X_train)+len(X_test)):.1%})")
        print(f"Test: {len(X_test)} samples ({len(X_test)/(len(X_train)+len(X_test)):.1%})")
        print(f"Total features: {len(numeric_features)} numeric + {len(categorical_features)} categorical")
    
    return X_train, y_train, X_test, y_test, preprocessor


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def basic_clean(
    df: pd.DataFrame,
    target: str,
    drop_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Minimal, safe cleaning:
      - drop user-specified junk columns
      - drop columns that are entirely empty
      - drop rows with missing target
    
    NOTE: Does NOT drop duplicates - this should be done before calling this function
    """
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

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
      - optionally scales numeric features
      - one-hot encodes categorical features
    
    Note: No imputation - missing values should be handled before this step
    """
    transformers = []
    
    if numeric_features:
        if scale_numeric:
            transformers.append(("num", StandardScaler(), numeric_features))
        else:
            transformers.append(("num", "passthrough", numeric_features))
    
    if categorical_features:
        transformers.append((
            "cat", 
            OneHotEncoder(handle_unknown="ignore", sparse_output=True), 
            categorical_features
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,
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
    scale_numeric: bool = True,
    drop_missing: bool = True
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, ColumnTransformer]:
    """
    Full Phase-1 prep:
      - clean df
      - infer (or use provided) feature lists
      - DROP rows with missing values (if drop_missing=True), SHOULD ALREADY BE DONE?
      - build preprocessor
      - split into train/test
    Returns: X_train, y_train, X_test, y_test, preprocessor
    """
    df = basic_clean(df, target=target, drop_cols=drop_cols)
    num_feats, cat_feats = infer_feature_lists(df, target, numeric_features, categorical_features)
    if len(num_feats) + len(cat_feats) == 0:
        raise ValueError("No features found after cleaning/inference. "
                         "Provide numeric_features/categorical_features explicitly.")

    # Drop rows with missing values in features
    if drop_missing:
        initial_len = len(df)
        feature_cols = num_feats + cat_feats
        df = df.dropna(subset=feature_cols)
        dropped = initial_len - len(df)
        #if dropped > 0:
        #    print(f"\nDropped {dropped} rows with missing values ({dropped/initial_len:.2%})")

    preprocessor = build_preprocessor(num_feats, cat_feats, scale_numeric=scale_numeric)

    X = df[num_feats + cat_feats]
    y = df[target].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, y_train, X_test, y_test, preprocessor


# =============================================================================
# MODEL UTILITIES
# =============================================================================

def make_model_pipeline(
    model,
    preprocessor: ColumnTransformer
) -> Pipeline:
    """
    Attach any sklearn regressor to the shared preprocessor.
    
    Example usage:
        pipeline = make_model_pipeline(LinearRegression(), preprocessor)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
    """
    return Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])


def evaluate(y_true, y_pred, dataset_name: str = None) -> Dict[str, float]:
    """
    Compute regression metrics: MAE, RMSE, R².
    
    Parameters:
    -----------
    y_true : array-like
        Ground truth target values
    y_pred : array-like
        Predicted target values
    dataset_name : str, optional
        If provided, prints formatted results
    
    Returns:
    --------
    dict with keys 'MAE', 'RMSE', 'R2'
    
    Example usage:
        train_metrics = evaluate_regression(y_train, train_pred, "Train")
        test_metrics = evaluate_regression(y_test, test_pred, "Test")
    """
    mae = mean_absolute_error(y_true, y_pred)
    
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        "MAE": round(mae, 4), 
        "RMSE": round(rmse, 4), 
        "R2": round(r2, 4)
    }
    
    if dataset_name:
        print(f"{dataset_name:10s} -> R²: {metrics['R2']:.4f}, MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}")
    
    return metrics