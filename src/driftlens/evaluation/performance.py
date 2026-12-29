
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def evaluate_model_performance(
    y_true,
    y_pred,
    y_probability=None,
):
    """
    Evaluate a classification model using actual labels
    and model predictions.

    Bank Marketing target:
        no  -> 0
        yes -> 1
    """

    if len(y_true) == 0:
        raise ValueError("Actual labels cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual labels and predictions must have equal lengths."
        )

    valid_labels = {0, 1}

    if not set(y_true).issubset(valid_labels):
        raise ValueError(
            "Actual labels must contain only 0 and 1."
        )

    if not set(y_pred).issubset(valid_labels):
        raise ValueError(
            "Predictions must contain only 0 and 1."
        )

    if y_probability is not None:

        if len(y_probability) != len(y_true):
            raise ValueError(
                "Probabilities and actual labels must have equal lengths."
            )

        probabilities = np.asarray(y_probability, dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Probabilities must be finite numbers."
            )

        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError(
                "Probabilities must be between 0 and 1."
            )

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    if (
        y_probability is not None
        and len(set(y_true)) == 2
    ):
        roc_auc = roc_auc_score(
            y_true,
            y_probability,
        )
    else:
        roc_auc = None

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    return {
        "record_count": len(y_true),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        "confusion_matrix": matrix.tolist(),
    }


def interpret_performance(metrics):

    f1 = metrics["f1_score"]

    if f1 >= 0.80:
        return "GOOD"

    elif f1 >= 0.60:
        return "MODERATE"

    return "NEEDS_ATTENTION"
