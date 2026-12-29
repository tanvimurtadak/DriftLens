
import pytest

from src.driftlens.monitoring.statistical_tests import (
    calculate_ks_test,
    calculate_chi_square_test,
    interpret_test_result,
)


# Test 1: KS test should detect a distribution change
def test_ks_detects_distribution_change():
    reference = [10, 12, 13, 14, 15, 16, 17, 18]
    current = [50, 52, 53, 54, 55, 56, 57, 58]

    result = calculate_ks_test(reference, current)

    assert result["drift_detected"] is True
    assert result["p_value"] < 0.05


# Test 2: KS test should not detect drift in identical data
def test_ks_no_drift_for_identical_data():
    reference = [10, 20, 30, 40, 50]
    current = [10, 20, 30, 40, 50]

    result = calculate_ks_test(reference, current)

    assert result["drift_detected"] is False
    assert result["p_value"] >= 0.05


# Test 3: Chi-square test should detect categorical changes
def test_chi_square_detects_distribution_change():
    reference = ["A"] * 50 + ["B"] * 50
    current = ["A"] * 90 + ["B"] * 10

    result = calculate_chi_square_test(reference, current)

    assert result["drift_detected"] is True
    assert result["p_value"] < 0.05


# Test 4: Chi-square test should not detect drift
# when both categorical distributions are identical
def test_chi_square_no_drift_for_identical_data():
    reference = ["A"] * 50 + ["B"] * 50
    current = ["A"] * 50 + ["B"] * 50

    result = calculate_chi_square_test(reference, current)

    assert result["drift_detected"] is False
    assert result["p_value"] >= 0.05


# Test 5: KS test should reject empty input
def test_ks_empty_input():
    with pytest.raises(ValueError):
        calculate_ks_test([], [1, 2, 3])


# Test 6: Chi-square test should reject empty input
def test_chi_square_empty_input():
    with pytest.raises(ValueError):
        calculate_chi_square_test([], ["A", "B"])


# Test 7: Interpretation function should return a useful message
def test_interpret_result():
    result = calculate_ks_test(
        [1, 2, 3, 4, 5],
        [20, 21, 22, 23, 24]
    )

    interpretation = interpret_test_result(result)

    assert isinstance(interpretation, str)
    assert len(interpretation) > 0
