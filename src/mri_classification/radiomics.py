
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from radiomics import featureextractor
from tqdm import tqdm

logging.getLogger("radiomics").setLevel(logging.ERROR)


def build_extractor(label: int = 255, normalize: bool = True):
    """Create a PyRadiomics extractor with the selected feature classes."""
    extractor = featureextractor.RadiomicsFeatureExtractor(
        label=label,
        normalize=normalize,
    )

    extractor.disableAllFeatures()

    for feature_class in ("firstorder", "glcm", "glszm", "glrlm"):
        extractor.enableFeatureClassByName(feature_class)

    return extractor


def load_bilateral_info(clinical_features_path: str | Path) -> dict[str, str]:
    """Load bilateral cancer information"""
    clinical_features = pd.read_excel(clinical_features_path, header=1)

    clinical_features.columns = clinical_features.columns.astype(str).str.strip()

    required_columns = {"Patient ID", "Bilateral Information"}
    missing_columns = required_columns - set(clinical_features.columns)

    if missing_columns:
        raise ValueError(f"Missing required clinical columns: {sorted(missing_columns)}")

    clinical_features = clinical_features.dropna(subset=["Patient ID"]).copy()

    clinical_features["Patient ID"] = clinical_features["Patient ID"].astype(str).str.strip()

    clinical_features["Bilateral Information"] = (
        clinical_features["Bilateral Information"]
        .astype("string")
        .str.strip()
    )

    return clinical_features.set_index("Patient ID")["Bilateral Information"].to_dict()


def extract_radiomics_features(
    extracted_root: str | Path,
    annotation_boxes: pd.DataFrame,
    clinical_features: pd.DataFrame,
    label_value: int = 255,
    normalize: bool = True,
) -> pd.DataFrame:
    """Extract central-slice radiomics for lesion and eligible masks.

    Output columns include PatientNumber, Series, CentralSlice, Label, and PyRadiomics
    features.
    """
    root = Path(extracted_root) / "DICOM_Images"
    extractor = build_extractor(label=label_value, normalize=normalize)
    records: list[dict] = []

    patient_dirs = sorted(root.glob("Breast_MRI_*"))
    for patient_dir in tqdm(
        patient_dirs,
        desc="Extracting radiomics",
    ):
        patient_num = int(patient_dir.name[-3:])
        annotation = annotation_boxes.iloc[patient_num - 1]
        center = (int(annotation["Start Slice"]) + int(annotation["End Slice"])) // 2

        clinical_row = clinical_features.iloc[patient_num]
        is_not_bilateral = str(clinical_row["Bilateral Information"]).strip() == "0"

        for series_dir in sorted(path for path in patient_dir.iterdir() if path.is_dir()):
            series_name = series_dir.name
            series_num = 0 if series_name == "pre" else int(series_name[-1])
            image_path = series_dir / f"{patient_dir.name}_{series_name}_{center:03d}.png"
            if not image_path.exists():
                continue

            lesion_path = _replace_folder(image_path, "DICOM_Images", "lesion_masks")
            mirrored_path = _replace_folder(image_path, "DICOM_Images", "non_lesion_masks")
            if not lesion_path.exists():
                continue

            lesion_result = extractor.execute(str(image_path), str(lesion_path))
            records.append({
                "PatientNumber": patient_num,
                "Series": series_num,
                "CentralSlice": center,
                "Label": 1,
                **_feature_values(lesion_result),
            })

            if is_not_bilateral and mirrored_path.exists():
                mirrored_result = extractor.execute(str(image_path), str(mirrored_path))
                records.append({
                    "PatientNumber": patient_num,
                    "Series": series_num,
                    "CentralSlice": center,
                    "Label": 0,
                    **_feature_values(mirrored_result),
                })

    if not records:
        raise ValueError(
            f"No radiomics records were extracted from {root}. "
            "Check folder layout, central-slice filenames, and masks."
        )
    return pd.DataFrame.from_records(records)


def _replace_folder(path: Path, old: str, new: str) -> Path:
    parts = list(path.parts)
    try:
        parts[parts.index(old)] = new
    except ValueError:
        return path.parent.parent / new / path.parent.name / path.name
    return Path(*parts)


def _feature_values(result: dict) -> dict:
    """Return radiomics features as native Python scalar values."""
    return {
        key: value.item() if isinstance(value, np.ndarray) else value
        for key, value in result.items()
        # don't keep diagnostics metadata
        if not key.startswith("diagnostics_")
    }
