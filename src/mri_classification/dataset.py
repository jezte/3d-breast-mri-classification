from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_by_patient(
    features: pd.DataFrame,
    train_fraction: float = 0.85,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by patient so the same patient cannot occur in both sets."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    required = {"PatientNumber"}
    if not required.issubset(features.columns):
        raise ValueError(f"Missing required column: {required}")

    groups = features["PatientNumber"]
    splitter = GroupShuffleSplit(
        n_splits=1, train_size=train_fraction, random_state=random_seed
    )

    train_idx, test_idx = next(splitter.split(features, groups=groups))

    train = features.iloc[train_idx].reset_index(drop=True)
    test = features.iloc[test_idx].reset_index(drop=True)

    return train, test


def make_series_subset(
    data: pd.DataFrame, series_ids: list[int],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features, labels, and patient groups for the requested MRI series."""
    subset = data.loc[data["Series"].isin(series_ids)].copy()

    excluded = {"PatientNumber", "Series", "CentralSlice", "Label"}

    feature_columns = [column for column in subset.columns if column not in excluded]

    if not feature_columns:
        raise ValueError("No feature columns found in input table.")

    X = subset[feature_columns]
    y = subset["Label"].astype(int)
    groups = subset["PatientNumber"]

    return X, y, groups


def save_splits(
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_path: str | Path,
    test_path: str | Path,
) -> None:
    """Save training and test DataFrames as CSV files."""
    train_path, test_path = Path(train_path), Path(test_path)

    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
