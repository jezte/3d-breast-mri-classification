import pandas as pd

from mri_classification import dataset


def test_split_keeps_patients_separate():
    data = pd.DataFrame({
        "PatientNumber": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "Series": [0, 1] * 5,
        "CentralSlice": [10] * 10,
        "Label": [0, 1] * 5,
        "feature_a": range(10),
    })

    train, test = dataset.split_by_patient(
        data,
        train_fraction=0.6,
        random_seed=7,
    )

    assert set(train.PatientNumber).isdisjoint(set(test.PatientNumber))


def test_series_subset_excludes_metadata():
    data = pd.DataFrame({
        "PatientNumber": [1, 1, 2],
        "Series": [0, 1, 2],
        "CentralSlice": [5, 5, 6],
        "Label": [0, 1, 1],
        "feature_a": [0.1, 0.2, 0.3],
    })

    X, y, groups = dataset.make_series_subset(data, [1, 2])

    assert list(X.columns) == ["feature_a"]
    assert y.tolist() == [1, 1]
    assert groups.tolist() == [1, 2]

    assert "PatientNumber" not in X.columns
    assert "Label" not in X.columns
    assert X.index.equals(y.index)
    assert X.index.equals(groups.index)


def test_save_splits(tmp_path):
    train = pd.DataFrame({
        "PatientNumber": [1, 2],
        "Label": [1, 0],
        "feature_a": [0.1, 0.2],
    })

    test = pd.DataFrame({
        "PatientNumber": [3],
        "Label": [1],
        "feature_a": [0.3],
    })

    train_path = tmp_path / "train" / "features_train.csv"
    test_path = tmp_path / "test" / "features_test.csv"

    dataset.save_splits(train, test, train_path, test_path)

    assert train_path.exists()
    assert test_path.exists()

    saved_train = pd.read_csv(train_path)
    saved_test = pd.read_csv(test_path)

    pd.testing.assert_frame_equal(saved_train, train)
    pd.testing.assert_frame_equal(saved_test, test)
