
from mri_classification.config import ensure_output_dirs


def test_ensure_output_dirs_creates_configured_directories(tmp_path):
    config = {
        "paths": {
            "extracted_root": tmp_path / "interim" / "extracted_slices",
            "features_csv": tmp_path / "processed" / "radiomics_features.csv",
            "train_csv": tmp_path / "processed" / "features_train.csv",
            "test_csv": tmp_path / "processed" / "features_test.csv",
            "models_dir": tmp_path / "processed" / "models",
            "reports_dir": tmp_path / "reports",
        }
    }

    ensure_output_dirs(config)

    expected_directories = [
        tmp_path / "interim" / "extracted_slices",
        tmp_path / "processed",
        tmp_path / "processed" / "models",
        tmp_path / "reports",
    ]

    for directory in expected_directories:
        assert directory.is_dir()
