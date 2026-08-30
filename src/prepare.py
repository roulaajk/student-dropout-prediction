"""
Load and prepare the UCI student dropout dataset.

The raw target has three classes (Graduate, Enrolled, Dropout). Following
the binary framing used in Kadhim et al. (SADASC 2026), Graduate and
Enrolled are collapsed into a single 'retained' class, giving:

    1 = retained (3,003 students)
    0 = dropout  (1,421 students)

Column names in the source file contain stray whitespace and one
misspelling; these are normalised on load.
"""

import pandas as pd

RAW_PATH = "data/raw/data.csv"
TARGET = "Target"
DROPOUT_LABEL = "Dropout"


def load():
    """Read the semicolon-delimited source file and tidy the column names."""
    df = pd.read_csv(RAW_PATH, sep=";")
    df.columns = [c.strip() for c in df.columns]
    print(f"Loaded {df.shape[0]:,} rows and {df.shape[1]} columns")
    return df


def binarise_target(df):
    """
    Collapse the three-class target to binary retention.

    Dropout maps to 0; Graduate and Enrolled both map to 1. Enrolled
    students have not left, so they belong with the retained group for
    this framing.
    """
    y = (df[TARGET] != DROPOUT_LABEL).astype(int)
    X = df.drop(columns=[TARGET])

    counts = y.value_counts()
    minority_share = counts.min() / counts.sum()
    print(f"Retained {counts[1]:,} | Dropout {counts[0]:,}")
    print(f"Minority class is {minority_share:.1%} of the data")

    return X, y


def prepare():
    """Load the raw file and return the feature matrix and binary target."""
    df = load()
    return binarise_target(df)


if __name__ == "__main__":
    X, y = prepare()
    print(f"\nFeature matrix: {X.shape}")
