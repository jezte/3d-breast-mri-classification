
import numpy as np
import pandas as pd
import pytest

from mri_classification.sklearn_models import tune_knn


@pytest.mark.parametrize("n_splits", [2, 5])
def test_tune_knn_keeps_patients_separate(n_splits):
    rng = np.random.default_rng(42)

    groups = np.repeat(np.arange(10), 2)
    y = np.tile([0, 1], 10)

    X = pd.DataFrame({
        "feature_a": rng.normal(size=20),
        "feature_b": rng.normal(size=20),
    })

    search = tune_knn(
        X_train=X,
        y_train=y,
        groups_train=groups,
        n_splits=n_splits,
        random_seed=42,
    )

    assert search.best_estimator_ is not None
    assert search.best_params_ is not None

    for train_idx, validation_idx in search.cv.split(X, y, groups):
        train_groups = set(groups[train_idx])
        validation_groups = set(groups[validation_idx])

        assert train_groups.isdisjoint(validation_groups)
