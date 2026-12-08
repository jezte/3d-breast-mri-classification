from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from tqdm import tqdm

from .config import ensure_output_dirs
from .dataset import make_series_subset, save_splits, split_by_patient
from .evaluation import (
    classification_metrics,
    save_confusion_matrix,
    save_metrics,
    save_roc_curve,
)
from .imaging import prepare_extracted_slices
from .radiomics import extract_radiomics_features
from .sklearn_models import tune_knn

VALID_STAGES = {"prepare", "features", "split", "train", "evaluate", "all"}
MODEL_FILENAME = "models.joblib"


def validate_stage(stage: str) -> None:
    """Check whether the requested pipeline stage is valid."""
    if stage not in VALID_STAGES:
        raise ValueError(
            f"Invalid stage '{stage}'. Choose from: {sorted(VALID_STAGES)}"
        )


def prepare_stage(paths: dict) -> int:
    """Extract annotated DICOM slices and create lesion masks."""
    print("Loading annotation boxes...", flush=True)
    annotations = pd.read_excel(paths["annotation_boxes"])
    print("Annotation boxes loaded.", flush=True)

    print("Loading filepath mapping (this may take a while)...", flush=True)
    mapping = pd.read_excel(paths["filepath_mapping"])
    print(f"Filepath mapping loaded ({len(mapping)} rows).", flush=True)

    print("Starting DICOM slice preparation...", flush=True)
    count = prepare_extracted_slices(
        annotation_boxes=annotations,
        filepath_mapping=mapping,
        dicom_root=paths["dicom_root"],
        output_root=paths["extracted_root"],
    )

    print(f"Prepared {count} slices.")
    return count


def features_stage(paths: dict, experiment: dict) -> int:
    """Extract radiomics features and save them to CSV."""
    print("Loading annotation boxes...", flush=True)
    annotations = pd.read_excel(paths["annotation_boxes"])
    print("Annotation boxes loaded.", flush=True)

    print("Loading clinical features...", flush=True)
    clinical = pd.read_excel(paths["clinical_features"], header=1)
    print("Clinical features loaded.", flush=True)

    print("Starting radiomics feature extraction...", flush=True)
    features = extract_radiomics_features(
        extracted_root=paths["extracted_root"],
        annotation_boxes=annotations,
        clinical_features=clinical,
        label_value=experiment["radiomics_label"],
        normalize=experiment["normalize_images"],
    )

    output_path = Path(paths["features_csv"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    print(f"Extracted {len(features)} feature records.")
    return len(features)


def split_stage(paths: dict, experiment: dict) -> tuple[int, int]:
    """Split the feature dataset by patient and save both subsets."""
    features = pd.read_csv(paths["features_csv"])

    train, test = split_by_patient(
        features,
        train_fraction=experiment["train_fraction"],
        random_seed=experiment["random_seed"],
    )

    save_splits(train, test, paths["train_csv"], paths["test_csv"])

    print(f"Training samples: {len(train)}, test samples: {len(test)}")
    return len(train), len(test)


def train_stage(paths: dict, experiment: dict) -> dict:
    """Train and save a kNN model for each configured series combination."""
    train = pd.read_csv(paths["train_csv"])
    models = {}

    for name, series_ids in tqdm(
        experiment["series_combinations"].items(),
        total=len(experiment["series_combinations"]),
        desc="Training models",
    ):
        X_train, y_train, groups_train = make_series_subset(train, series_ids)

        search = tune_knn(
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            n_splits=experiment["cv_folds"],
            random_seed=experiment["random_seed"],
        )

        models[name] = search

        print(f"{name}: best parameters = {search.best_params_}")
        print(f"{name}: best CV score = {search.best_score_:.4f}")

    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    models_path = models_dir / MODEL_FILENAME
    joblib.dump(models, models_path)

    print(f"Models saved to {models_path}")
    return models


def load_trained_models(models_dir: str | Path) -> dict:
    """Load previously trained models."""
    models_path = Path(models_dir) / MODEL_FILENAME

    if not models_path.is_file():
        raise FileNotFoundError(f"Trained models not found: {models_path}")

    return joblib.load(models_path)


def evaluate_stage(
    paths: dict,
    experiment: dict,
    models: dict | None = None,
) -> pd.DataFrame:
    """Evaluate trained models on the held-out test set."""
    if models is None:
        models = load_trained_models(paths["models_dir"])

    test = pd.read_csv(paths["test_csv"])

    reports_dir = Path(paths["reports_dir"])
    figures_dir = reports_dir / "figures"
    metrics_dir = reports_dir / "metrics"

    results = []

    for name, series_ids in experiment["series_combinations"].items():
        X_test, y_test, _ = make_series_subset(test, series_ids)

        model = models[name].best_estimator_

        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]

        metrics = classification_metrics(y_test, y_pred, y_score)

        results.append({
            "series_combination": name,
            **metrics,
        })

        save_confusion_matrix(
            y_test,
            y_pred,
            figures_dir / f"confusion_matrix_{name}.png",
            title=f"Confusion Matrix - {name}",
        )

        save_roc_curve(
            y_test,
            y_score,
            figures_dir / f"roc_curve_{name}.png",
            title=f"ROC Curve - {name}",
        )

    save_metrics(
        results,
        metrics_dir / "classification_metrics.csv",
    )

    return pd.DataFrame(results)


# Run stage
def run_stage(config: dict, stage: str):
    """Run one pipeline stage or the complete pipeline."""
    validate_stage(stage)
    ensure_output_dirs(config)

    paths = config["paths"]
    experiment = config["experiment"]

    if stage == "prepare":
        return prepare_stage(paths)

    if stage == "features":
        return features_stage(paths, experiment)

    if stage == "split":
        return split_stage(paths, experiment)

    if stage == "train":
        return train_stage(paths, experiment)

    if stage == "evaluate":
        return evaluate_stage(paths, experiment)

    if stage == "all":
        print("\n[1/5] Preparing DICOM slices...")
        prepare_stage(paths)

        print("\n[2/5] Extracting radiomics features...")
        features_stage(paths, experiment)

        print("\n[3/5] Splitting dataset...")
        split_stage(paths, experiment)

        print("\n[4/5] Training models...")
        models = train_stage(paths, experiment)

        print("\n[5/5] Evaluating models...")
        return evaluate_stage(paths, experiment, models)
