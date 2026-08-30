"""
Run the full comparison: six rebalancing conditions, identical model.

Each condition trains the same architecture on the same split, differing
only in how the training data is resampled. Evaluation is always on the
untouched test set, which keeps the real class distribution.

All metrics use pos_label=0, so they measure performance on the dropout
class. Recall answers: of the students who actually left, how many did
the model catch?
"""

import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

from src.prepare import prepare
from src.preprocessing import make_splits, impute_median, scale
from src.rebalancing import get_samplers, resample
from src.model import build_model, train
from src.reduction import apply_pca

THRESHOLD = 0.5
RESULTS_PATH = "outputs/rebalancing_comparison.csv"


def evaluate(model, X_test, y_test):
    probabilities = model.predict(X_test, verbose=0).ravel()
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, pos_label=0),
        "Recall": recall_score(y_test, predictions, pos_label=0),
        "F1": f1_score(y_test, predictions, pos_label=0),
        "AUC": roc_auc_score(1 - y_test, 1 - probabilities),
    }


def main():
    X, y = prepare()

    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)
    X_train, X_val, X_test = impute_median(X_train, X_val, X_test)
    X_train, X_val, X_test, _ = scale(X_train, X_val, X_test)

    X_train_pca, X_val_pca, X_test_pca, _ = apply_pca(X_train, X_val, X_test)

    conditions = {
        "raw": (X_train, X_val, X_test),
        "PCA": (X_train_pca, X_val_pca, X_test_pca),
    }

    rows = []
    for feature_set, (X_tr, X_v, X_te) in conditions.items():
        for name, sampler in get_samplers().items():
            label = f"{name} ({feature_set})"
            print(f"\nTraining: {label}")

            X_balanced, y_balanced = resample(sampler, X_tr, y_train)
            print(f"  Training set: {len(y_balanced):,} rows, "
                  f"{X_balanced.shape[1]} features")

            model = build_model(n_features=X_balanced.shape[1])
            train(model, X_balanced, y_balanced, X_v, y_val)

            scores = evaluate(model, X_te, y_test)
            scores["Method"] = label
            rows.append(scores)

            print(f"  Accuracy {scores['Accuracy']:.3f} | "
                  f"Recall {scores['Recall']:.3f} | "
                  f"F1 {scores['F1']:.3f}")

    results = pd.DataFrame(rows).set_index("Method").round(3)
    results.to_csv(RESULTS_PATH)

    print("\n" + "=" * 60)
    print(results.to_string())
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
