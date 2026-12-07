import matplotlib.pyplot as plt
import pandas as pd
import pytest

from mri_classification import evaluation


def test_classification_metrics():
    y_true = [0, 1, 1, 0, 1]
    y_pred = [0, 1, 0, 0, 1]
    y_score = [0.1, 0.9, 0.4, 0.2, 0.8]

    result = evaluation.classification_metrics(y_true, y_pred, y_score)

    assert result["accuracy"] == pytest.approx(0.8)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(0.8)
    assert result["auroc"] == pytest.approx(1.0)


def test_classification_metrics_without_scores():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]

    result = evaluation.classification_metrics(y_true, y_pred)

    assert "auroc" not in result
    assert result["accuracy"] == pytest.approx(0.75)


def test_classification_metrics_returns_none_for_auroc_with_one_class():
    y_true = pd.Series([1, 1, 1, 1])
    y_pred = pd.Series([1, 1, 0, 1])
    y_score = [0.9, 0.8, 0.3, 0.7]

    metrics = evaluation.classification_metrics(y_true, y_pred, y_score)

    assert metrics["accuracy"] == 0.75
    assert metrics["auroc"] is None


def test_save_confusion_matrix(tmp_path):
    y_true = [0, 1, 1, 0, 1]
    y_pred = [0, 1, 0, 0, 1]

    output_path = tmp_path / "figures" / "confusion_matrix.png"

    evaluation.save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        output_path=output_path,
        title="Test Confusion Matrix",
    )

    assert output_path.is_file()

    image = plt.imread(output_path)
    assert image.size > 0


def test_save_roc_curve(tmp_path):
    y_true = [0, 1, 1, 0, 1, 0]
    y_score = [0.1, 0.9, 0.7, 0.2, 0.8, 0.3]

    output_path = tmp_path / "figures" / "roc_curve.png"

    evaluation.save_roc_curve(
        y_true=y_true,
        y_score=y_score,
        output_path=output_path,
        title="Test ROC Curve",
    )

    assert output_path.is_file()

    image = plt.imread(output_path)
    assert image.size > 0


def test_save_roc_curve_skips_single_class_data(tmp_path):
    output_path = tmp_path / "roc_curve.png"

    evaluation.save_roc_curve(
        y_true=[1, 1, 1],
        y_score=[0.9, 0.8, 0.7],
        output_path=output_path,
        title="Test ROC Curve",
    )

    assert not output_path.exists()


def test_save_metrics(tmp_path):
    metrics = [
        {
            "model": "kNN",
            "accuracy": 0.85,
            "precision": 0.80,
            "recall": 0.90,
            "f1": 0.85,
            "auroc": 0.88,
        }
    ]

    output_path = tmp_path / "metrics" / "results.csv"

    evaluation.save_metrics(metrics, output_path)

    assert output_path.is_file()

    saved_metrics = pd.read_csv(output_path)

    assert saved_metrics.shape == (1, 6)
    assert saved_metrics.loc[0, "model"] == "kNN"
    assert saved_metrics.loc[0, "accuracy"] == pytest.approx(0.85)
