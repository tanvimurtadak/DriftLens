
import pytest

from src.driftlens.evaluation.performance import (
    evaluate_model_performance,
    interpret_performance,
)


def test_perfect_predictions():

    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 1]
    probabilities = [0.1, 0.9, 0.2, 0.8]

    result = evaluate_model_performance(
        y_true,
        y_pred,
        probabilities,
    )

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["roc_auc"] == 1.0


def test_incorrect_predictions():

    y_true = [0, 1, 0, 1]
    y_pred = [1, 0, 1, 0]

    result = evaluate_model_performance(
        y_true,
        y_pred,
    )

    assert result["accuracy"] == 0.0
    assert result["f1_score"] == 0.0


def test_confusion_matrix():

    result = evaluate_model_performance(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
    )

    assert result["confusion_matrix"] == [
        [1, 1],
        [1, 1],
    ]


def test_empty_labels():

    with pytest.raises(ValueError):
        evaluate_model_performance([], [])


def test_different_lengths():

    with pytest.raises(ValueError):
        evaluate_model_performance(
            [0, 1],
            [0],
        )


def test_invalid_labels():

    with pytest.raises(ValueError):
        evaluate_model_performance(
            [0, 2],
            [0, 1],
        )


def test_probability_length():

    with pytest.raises(ValueError):
        evaluate_model_performance(
            [0, 1],
            [0, 1],
            [0.2],
        )


def test_single_class_auc():

    result = evaluate_model_performance(
        [0, 0, 0],
        [0, 0, 1],
        [0.1, 0.2, 0.8],
    )

    assert result["roc_auc"] is None


def test_performance_interpretation():

    assert interpret_performance(
        {"f1_score": 0.90}
    ) == "GOOD"

    assert interpret_performance(
        {"f1_score": 0.70}
    ) == "MODERATE"

    assert interpret_performance(
        {"f1_score": 0.40}
    ) == "NEEDS_ATTENTION"
