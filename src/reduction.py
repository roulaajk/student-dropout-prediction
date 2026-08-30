"""
Dimensionality reduction via PCA.

The number of components is chosen as the minimum needed to retain 98% of
total variance, matching the criterion used in Kadhim et al. (SADASC 2026).

PCA is fitted on the training split only. Fitting it on the full dataset
would let the component directions be shaped by held-out data, which is a
subtle but real form of leakage.
"""

from sklearn.decomposition import PCA

VARIANCE_THRESHOLD = 0.98


def apply_pca(X_train, X_val, X_test, threshold=VARIANCE_THRESHOLD):
    """
    Fit PCA on the training split and project all three splits into the
    reduced space. Returns the transformed arrays and the fitted object.
    """
    pca = PCA(n_components=threshold, svd_solver="full")

    X_train_reduced = pca.fit_transform(X_train)
    X_val_reduced = pca.transform(X_val)
    X_test_reduced = pca.transform(X_test)

    retained = pca.explained_variance_ratio_.sum()
    print(f"PCA: {X_train.shape[1]} features to {pca.n_components_} components "
          f"({retained:.1%} variance retained)")

    return X_train_reduced, X_val_reduced, X_test_reduced, pca
