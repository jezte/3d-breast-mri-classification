
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def tune_knn(
    X_train,
    y_train,
    groups_train,
    n_splits: int = 5,
    random_seed: int = 42,
) -> GridSearchCV:
    """Tune a scaled kNN pipeline using stratified, patient-grouped cross-validation.

    Scaling is performed independently within each cross-validation fold.
    Samples belonging to the same patient are kept in the same fold.
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier()),
    ])

    parameter_grid = {
        "classifier__n_neighbors": [1, 2, 3, 5, 10],
        "classifier__metric": ["euclidean", "chebyshev", "manhattan"],
    }

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )

    search = GridSearchCV(
        pipeline,
        parameter_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_train, y_train, groups=groups_train)

    return search
