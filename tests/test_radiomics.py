
from pathlib import Path

import pandas as pd
import pytest

from mri_classification import radiomics


def test_build_extractor():
    extractor = radiomics.build_extractor()

    assert extractor.settings["label"] == 255
    assert extractor.settings["normalize"] is True

    expected_classes = {"firstorder", "glcm", "glszm", "glrlm"}
    enabled_classes = set(extractor.enabledFeatures)

    assert enabled_classes == expected_classes


def test_load_bilateral_info(tmp_path):
    clinical_path = tmp_path / "clinical_features.xlsx"

    data = [
        ["Patient Information", "Clinical Information"],
        [" Patient ID ", " Bilateral Information "],
        [None, "Bilateral breast cancer? {0=no, 1=yes}"],
        [" Breast_MRI_001 ", 0],
        ["Breast_MRI_002", 1],
        ["Breast_MRI_003", "NC "],
        ["Breast_MRI_004", None],
        [None, 0],
    ]

    pd.DataFrame(data).to_excel(
        clinical_path,
        index=False,
        header=False,
    )

    bilateral_by_patient = radiomics.load_bilateral_info(clinical_path)

    assert bilateral_by_patient["Breast_MRI_001"] == "0"
    assert bilateral_by_patient["Breast_MRI_002"] == "1"
    assert bilateral_by_patient["Breast_MRI_003"] == "NC"
    assert pd.isna(bilateral_by_patient["Breast_MRI_004"])

    assert len(bilateral_by_patient) == 4
    assert "Breast_MRI_001" in bilateral_by_patient
    assert None not in bilateral_by_patient


# Allows us to execute the same test multiple times with different inputs
# (for every row, run the entire test function with those two parameter values)
@pytest.mark.parametrize(
    ("bilateral_value", "expected_labels"),
    [
        ("0", [1, 0]),
        ("1", [1]),
        ("NC", [1]),
        (float("nan"), [1]),
    ],
)
def test_extract_radiomics_features(
    tmp_path,
    monkeypatch,
    bilateral_value,
    expected_labels,
):
    extracted_root = tmp_path / "extracted"

    # Create the expected directory structure
    image_path = (
        extracted_root
        / "DICOM_Images"
        / "Breast_MRI_001"
        / "pre"
        / "Breast_MRI_001_pre_014.png"
    )

    lesion_path = (
        extracted_root
        / "lesion_masks"
        / "Breast_MRI_001"
        / "pre"
        / "Breast_MRI_001_pre_014.png"
    )

    mirrored_path = (
        extracted_root
        / "non_lesion_masks"
        / "Breast_MRI_001"
        / "pre"
        / "Breast_MRI_001_pre_014.png"
    )
    # create the parent directories and empty files
    for path in (image_path, lesion_path, mirrored_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    # The central slice should be (10 + 18) // 2 = 14
    annotation_boxes = pd.DataFrame([
        {
            "Patient ID": "Breast_MRI_001",
            "Start Slice": 10,
            "End Slice": 18,
            "Start Row": 2,
            "End Row": 5,
            "Start Column": 3,
            "End Column": 6,
        }
    ])

    clinical_features = pd.DataFrame([
        {"Bilateral Information": "Description"},
        {"Bilateral Information": bilateral_value},
    ])

    # Fake extractor to avoid running actual PyRadiomics calculations
    class FakeExtractor:
        def __init__(self):
            self.calls = []

        def execute(self, image, mask):
            # keep a record of every call
            self.calls.append((image, mask))
            # let mean be 10 for lesion masks folder and 20 for non lesion folder
            mean_value = (
                10.0 if "lesion_masks" in Path(mask).parts else 20.0
            )

            return {
                "original_firstorder_Mean": mean_value,
                "diagnostics_Image-original_Size": 100,
            }

    fake_extractor = FakeExtractor()

    def fake_build_extractor(label, normalize):
        return fake_extractor

    monkeypatch.setattr(
        radiomics,
        "build_extractor",
        fake_build_extractor,
    )

    features = radiomics.extract_radiomics_features(
        extracted_root=extracted_root,
        annotation_boxes=annotation_boxes,
        clinical_features=clinical_features,
    )

    # Check which samples were extracted
    assert features["Label"].tolist() == expected_labels

    # Check patient, series, and central slice information
    assert features["PatientNumber"].tolist() == [1] * len(expected_labels)
    assert features["Series"].tolist() == [0] * len(expected_labels)
    assert features["CentralSlice"].tolist() == [14] * len(expected_labels)

    # Check that PyRadiomics diagnostic metadata was removed
    assert "diagnostics_Image-original_Size" not in features.columns

    # Check that the correct feature values were retained
    assert features["original_firstorder_Mean"].tolist() == [
        10.0 if label == 1 else 20.0
        for label in expected_labels
    ]

    # One extraction for the lesion, plus one if the mirrored region qualifies
    assert len(fake_extractor.calls) == len(expected_labels)
    # first one should be lesion
    assert fake_extractor.calls[0] == (
        str(image_path),
        str(lesion_path),
    )
    # second one should be non lesion
    if bilateral_value == "0":
        assert fake_extractor.calls[1] == (
            str(image_path),
            str(mirrored_path),
        )
