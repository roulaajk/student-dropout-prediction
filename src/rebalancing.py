"""
Class-rebalancing strategies.

Five approaches are compared under identical training conditions, following
the design in Kadhim et al. (SADASC 2026). Resampling is applied to the
training split only — never to validation or test, which must retain the
real class distribution for evaluation to mean anything.
"""

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, RandomOverSampler
from imblearn.under_sampling import NearMiss, RandomUnderSampler

SEED = 42


def get_samplers():
    """
    Return the samplers to compare, keyed by display name.

    'None' is included as the unbalanced baseline: without it there is no
    way to tell whether rebalancing helped or simply moved the metrics
    around.
    """
    return {
        "None (baseline)": None,
        "SMOTE + Tomek": SMOTETomek(random_state=SEED),
        "ADASYN": ADASYN(random_state=SEED),
        "NearMiss": NearMiss(version=1),
        "Random oversampling": RandomOverSampler(random_state=SEED),
        "Random undersampling": RandomUnderSampler(random_state=SEED),
    }


def resample(sampler, X_train, y_train):
    """
    Apply a sampler to the training data.

    Passing None returns the data unchanged, so the baseline runs through
    exactly the same code path as the rebalanced conditions.
    """
    if sampler is None:
        return X_train, y_train

    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
    return X_resampled, y_resampled
