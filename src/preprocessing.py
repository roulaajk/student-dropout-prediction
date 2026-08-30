"""
Preprocessing for the student dropout dataset.

Every transform is fitted on the training split only, then applied to
validation and test. This prevents information from the held-out data
leaking into the model through scaling or imputation statistics.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


MISSING_ROW_THRESHOLD = 0.5


def load_data(path):
    """Load the raw dataset and report its shape."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]:,} rows and {df.shape[1]} columns")
    return df


def drop_sparse_rows(df, threshold=MISSING_ROW_THRESHOLD):
    """Remove rows missing more than `threshold` of their values."""
    before = len(df)
    df = df[df.isna().mean(axis=1) <= threshold]
    print(f"Dropped {before - len(df):,} rows above the missingness threshold")
    return df


def split_features_target(df, target_column):
    """Separate the feature matrix from the target vector."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def make_splits(X, y, seed=42):
    """
    Split into train (70%), validation (15%) and test (15%),
    stratified on the target so class balance is preserved.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    print(f"Train {len(X_train):,} | Validation {len(X_val):,} | Test {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def impute_median(X_train, X_val, X_test):
    """Fill missing values using medians computed on the training split only."""
    medians = X_train.median()
    return (
        X_train.fillna(medians),
        X_val.fillna(medians),
        X_test.fillna(medians),
    )


def scale(X_train, X_val, X_test):
    """Standardise to zero mean and unit variance, fitted on training only."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    return (
        X_train_scaled,
        scaler.transform(X_val),
        scaler.transform(X_test),
        scaler,
    )
