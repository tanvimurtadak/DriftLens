
import pandas as pd
import pytest

from src.driftlens.monitoring.domain_classifier import (
    prepare_domain_data,
    build_domain_classifier,
)


# Test 1: Check whether reference and current data
# are combined correctly
def test_prepare_domain_data():

    reference = pd.DataFrame({
        "age": [25, 30, 35],
        "job": ["admin", "technician", "student"],
        "duration": [100, 200, 300],
        "y": ["no", "yes", "no"],
    })

    current = pd.DataFrame({
        "age": [40, 45, 50],
        "job": ["admin", "student", "technician"],
        "duration": [150, 250, 350],
        "y": ["yes", "no", "yes"],
    })

    X, y = prepare_domain_data(reference, current)

    assert len(X) == 6
    assert len(y) == 6

    # Target and leakage columns should be removed
    assert "y" not in X.columns
    assert "duration" not in X.columns

    # Reference = 0, Current = 1
    assert y.value_counts().to_dict() == {0: 3, 1: 3}


# Test 2: Check whether the domain classifier pipeline builds
def test_domain_classifier_builds():

    X = pd.DataFrame({
        "age": [25, 30, 35, 40],
        "job": ["admin", "student", "admin", "student"],
    })

    model = build_domain_classifier(X)

    assert model is not None
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps


# Test 3: Different columns should raise an error
def test_mismatched_columns():

    reference = pd.DataFrame({
        "age": [25, 30],
        "job": ["admin", "student"],
    })

    current = pd.DataFrame({
        "age": [35, 40],
        "education": ["primary", "secondary"],
    })

    with pytest.raises(ValueError):
        prepare_domain_data(reference, current)
