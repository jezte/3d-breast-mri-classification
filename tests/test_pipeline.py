from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from mri_classification import pipeline


@pytest.mark.parametrize(
    "stage",
    ["prepare", "features", "split", "train", "evaluate", "all"],
)
def test_validate_stage_accepts_valid_stages(stage):
    pipeline.validate_stage(stage)


def test_validate_stage_rejects_invalid_stage():
    with pytest.raises(ValueError):
        pipeline.validate_stage("invalid")


@patch("mri_classification.pipeline.prepare_extracted_slices", return_value=10)
@patch("mri_classification.pipeline.pd.read_excel")
def test_prepare_stage(mock_read_excel, mock_prepare):
    paths = {
        "annotation_boxes": "annotations.xlsx",
        "filepath_mapping": "mapping.xlsx",
        "dicom_root": "dicom",
        "extracted_root": "extracted",
    }

    result = pipeline.prepare_stage(paths)

    assert result == 10
    assert mock_read_excel.call_count == 2
    mock_prepare.assert_called_once()


@patch("mri_classification.pipeline.extract_radiomics_features")
@patch("mri_classification.pipeline.pd.read_excel")
def test_features_stage(mock_read_excel, mock_extract, tmp_path):
    features = pd.DataFrame({"feature_1": [1.0, 2.0]})
    mock_extract.return_value = features

    paths = {
        "annotation_boxes": "annotations.xlsx",
        "clinical_features": "clinical.xlsx",
        "extracted_root": "extracted",
        "features_csv": tmp_path / "features.csv",
    }

    experiment = {
        "radiomics_label": 255,
        "normalize_images": True,
    }

    result = pipeline.features_stage(paths, experiment)

    assert result == 2
    pd.testing.assert_frame_equal(
        pd.read_csv(paths["features_csv"]),
        features,
    )


def test_split_stage(tmp_path):
    features = pd.DataFrame({
        "PatientNumber": np.repeat(range(1, 11), 2),
        "Label": [0, 1] * 10,
        "feature_1": range(20),
    })

    features_path = tmp_path / "features.csv"
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    features.to_csv(features_path, index=False)

    paths = {
        "features_csv": features_path,
        "train_csv": train_path,
        "test_csv": test_path,
    }

    experiment = {
        "train_fraction": 0.8,
        "random_seed": 42,
    }

    train_count, test_count = pipeline.split_stage(paths, experiment)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    assert train_count == len(train)
    assert test_count == len(test)
    assert set(train["PatientNumber"]).isdisjoint(
        set(test["PatientNumber"])
    )


def test_train_stage_saves_models(tmp_path):
    train = pd.DataFrame({
        "PatientNumber": [1, 1, 2, 2],
        "Series": [0, 1, 0, 1],
        "CentralSlice": [10, 10, 20, 20],
        "Label": [0, 1, 0, 1],
        "feature_1": [1.0, 2.0, 3.0, 4.0],
    })

    train_path = tmp_path / "train.csv"
    models_dir = tmp_path / "models"
    train.to_csv(train_path, index=False)

    paths = {
        "train_csv": train_path,
        "models_dir": models_dir,
    }

    experiment = {
        "series_combinations": {
            "all": [0, 1],
            "pre": [0],
        },
        "cv_folds": 2,
        "random_seed": 42,
    }

    fake_search = SimpleNamespace(
        best_params_={"classifier__n_neighbors": 3},
        best_score_=0.8,
    )

    with patch(
        "mri_classification.pipeline.tune_knn",
        return_value=fake_search,
    ) as mock_tune:
        models = pipeline.train_stage(paths, experiment)

    assert set(models) == {"all", "pre"}
    assert mock_tune.call_count == 2

    saved_models = joblib.load(models_dir / pipeline.MODEL_FILENAME)
    assert set(saved_models) == set(models)


def test_load_trained_models(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    expected_models = {"all": "test model"}
    joblib.dump(
        expected_models,
        models_dir / pipeline.MODEL_FILENAME,
    )

    result = pipeline.load_trained_models(models_dir)

    assert result == expected_models


def test_load_trained_models_raises_when_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.load_trained_models(tmp_path)


def test_evaluate_stage(tmp_path):
    test = pd.DataFrame({
        "PatientNumber": [1, 2, 3, 4],
        "Series": [0, 0, 1, 1],
        "CentralSlice": [10, 20, 30, 40],
        "Label": [0, 1, 0, 1],
        "feature_1": [1.0, 2.0, 3.0, 4.0],
    })

    test_path = tmp_path / "test.csv"
    test.to_csv(test_path, index=False)

    paths = {
        "test_csv": test_path,
        "reports_dir": tmp_path / "reports",
    }

    experiment = {
        "series_combinations": {
            "all": [0, 1],
            "pre": [0],
        },
    }

    fake_model = SimpleNamespace(
        predict=lambda X: np.resize([0, 1], len(X)),
        predict_proba=lambda X: np.column_stack((
            1 - np.resize([0.1, 0.9], len(X)),
            np.resize([0.1, 0.9], len(X)),
        )),
    )

    models = {
        "all": SimpleNamespace(best_estimator_=fake_model),
        "pre": SimpleNamespace(best_estimator_=fake_model),
    }

    with (
        patch(
            "mri_classification.pipeline.save_confusion_matrix"
        ) as mock_confusion,
        patch(
            "mri_classification.pipeline.save_roc_curve"
        ) as mock_roc,
    ):
        results = pipeline.evaluate_stage(paths, experiment, models)

    assert len(results) == 2
    assert set(results["series_combination"]) == {"all", "pre"}
    assert mock_confusion.call_count == 2
    assert mock_roc.call_count == 2

    metrics_path = (
        paths["reports_dir"]
        / "metrics"
        / "classification_metrics.csv"
    )
    assert metrics_path.is_file()


def test_evaluate_stage_loads_models_when_not_provided(tmp_path):
    test_path = tmp_path / "test.csv"

    pd.DataFrame({
        "PatientNumber": [],
        "Series": [],
        "CentralSlice": [],
        "Label": [],
    }).to_csv(test_path, index=False)

    paths = {
        "test_csv": test_path,
        "models_dir": tmp_path / "models",
        "reports_dir": tmp_path / "reports",
    }

    experiment = {"series_combinations": {}}

    with (
        patch(
            "mri_classification.pipeline.load_trained_models",
            return_value={},
        ) as mock_load,
    ):
        results = pipeline.evaluate_stage(paths, experiment)

    mock_load.assert_called_once_with(paths["models_dir"])
    assert results.empty
