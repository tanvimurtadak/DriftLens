
import pandas as pd
import pytest

from src.driftlens.simulation.drift_simulator import (
    apply_numeric_shift,
    inject_missing_values,
    shift_categorical_distribution,
    simulate_concept_drift,
    simulate_schema_change,
)


def sample_data():
    return pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "balance": [100, 200, 300, 400, 500, 600, 700, 800],
        "job": ["admin", "student", "admin", "technician",
                "student", "admin", "technician", "student"],
        "y": ["no", "yes", "no", "yes",
              "no", "yes", "no", "yes"],
    })


def test_numeric_shift_changes_mean():
    data = sample_data()

    shifted = apply_numeric_shift(
        data,
        columns=["age"],
        intensity=0.5,
    )

    assert shifted["age"].mean() > data["age"].mean()


def test_missingness_injection():
    data = sample_data()

    result = inject_missing_values(
        data,
        columns=["age"],
        intensity=0.5,
        random_state=42,
    )

    assert result["age"].isna().sum() == 4


def test_categorical_distribution_changes():
    data = sample_data()

    result = shift_categorical_distribution(
        data,
        column="job",
        intensity=0.5,
        random_state=42,
    )

    assert not result["job"].value_counts().equals(
        data["job"].value_counts()
    )


def test_concept_drift_changes_labels():
    data = sample_data()

    result = simulate_concept_drift(
        data,
        feature_column="balance",
        target_column="y",
        intensity=1.0,
        random_state=42,
    )

    assert (result["y"] != data["y"]).any()


def test_schema_change_drops_column():
    data = sample_data()

    result = simulate_schema_change(
        data,
        action="drop",
        column="age",
    )

    assert "age" not in result.columns
    assert "age" in data.columns


def test_invalid_intensity():
    data = sample_data()

    with pytest.raises(ValueError):
        apply_numeric_shift(
            data,
            columns=["age"],
            intensity=1.5,
        )
