from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true,
    y_pred,
    y_score=None,
) -> dict[str, float]:
    """Calculate standard binary-classification metrics."""
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_score is not None:
        if pd.Series(y_true).nunique() == 2:
            result["auroc"] = float(roc_auc_score(y_true, y_score))
        else:
            result["auroc"] = None

    return result


def save_confusion_matrix(
    y_true,
    y_pred,
    output_path: str | Path,
    title: str,
) -> None:
    """Generate and save a confusion matrix."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        ax=ax,
        colorbar=False,
    )

    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_roc_curve(
    y_true,
    y_score,
    output_path: str | Path,
    title: str,
) -> None:
    """Create and save an ROC curve when both classes are present."""
    if pd.Series(y_true).nunique() != 2:
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))

    RocCurveDisplay.from_predictions(
        y_true,
        y_score,
        ax=ax,
    )

    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_metrics(
    metrics: list[dict],
    output_path: str | Path,
) -> None:
    """Save evaluation metrics to a CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(metrics).to_csv(output_path, index=False)
