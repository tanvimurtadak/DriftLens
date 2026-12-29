import pytest

from src.driftlens.monitoring.psi import (
    calculate_psi,
    interpret_psi,
)


def test_identical_distributions():

    expected = [0.20, 0.30, 0.50]
    actual = [0.20, 0.30, 0.50]

    score = calculate_psi(expected, actual)

    assert score == pytest.approx(0.0)


def test_psi_is_positive():

    expected = [0.20, 0.30, 0.50]
    actual = [0.40, 0.20, 0.40]

    score = calculate_psi(expected, actual)

    assert score > 0


def test_different_array_lengths():

    with pytest.raises(ValueError):

        calculate_psi(
            [0.20, 0.80],
            [0.20, 0.30, 0.50]
        )


def test_invalid_distribution():

    with pytest.raises(ValueError):

        calculate_psi(
            [0.20, 0.20],
            [0.50, 0.50]
        )


def test_interpret_low():

    assert interpret_psi(0.05) == "LOW"


def test_interpret_moderate():

    assert interpret_psi(0.15) == "MODERATE"


def test_interpret_high():

    assert interpret_psi(0.30) == "HIGH"
