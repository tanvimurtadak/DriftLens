
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PSI CALCULATION
# --------------------------------------------------

def calculate_psi(
    expected,
    actual,
    epsilon=1e-6
):
    """
    Calculate Population Stability Index.

    Parameters
    ----------
    expected : array-like
        Reference proportions.

    actual : array-like
        Incoming proportions.

    epsilon : float
        Small value to prevent division by zero
        and logarithm of zero.

    Returns
    -------
    float
        PSI score.
    """

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if expected.shape != actual.shape:
        raise ValueError(
            "Expected and actual arrays must have "
            "the same shape."
        )

    if expected.ndim != 1:
        raise ValueError(
            "Expected and actual must be one-dimensional."
        )

    if len(expected) == 0:
        raise ValueError("Input arrays cannot be empty.")

    if not np.all(np.isfinite(expected)) or not np.all(
        np.isfinite(actual)
    ):
        raise ValueError(
            "Input arrays must contain finite values."
        )

    if np.any(expected < 0) or np.any(actual < 0):
        raise ValueError(
            "Proportions cannot be negative."
        )

    if not np.isclose(expected.sum(), 1.0):
        raise ValueError(
            "Expected proportions must sum to 1."
        )

    if not np.isclose(actual.sum(), 1.0):
        raise ValueError(
            "Actual proportions must sum to 1."
        )

    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)

    # Normalize after clipping.
    expected = expected / expected.sum()
    actual = actual / actual.sum()

    psi_values = (
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(np.sum(psi_values))


# --------------------------------------------------
# 2. INTERPRET PSI SCORE
# --------------------------------------------------

def interpret_psi(psi_score):

    if psi_score < 0.10:
        return "LOW"

    elif psi_score <= 0.25:
        return "MODERATE"

    else:
        return "HIGH"


# --------------------------------------------------
# 3. CREATE NUMERICAL DISTRIBUTIONS
# --------------------------------------------------

def calculate_numerical_psi(
    reference,
    current,
    bins=10
):
    """
    Calculate PSI for a numerical feature.

    Reference data defines the bin boundaries.
    Current data is measured using those same bins.
    """

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        raise ValueError(
            "Reference and current data must not be empty."
        )

    if reference.nunique() < 2:
        raise ValueError(
            "Reference feature must have at least "
            "two unique values."
        )

    # Define bins using reference data only.
    _, bin_edges = pd.cut(
        reference,
        bins=bins,
        retbins=True,
        duplicates="drop"
    )

    # Make outer boundaries include new extreme values.
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    reference_bins = pd.cut(
        reference,
        bins=bin_edges,
        include_lowest=True
    )

    current_bins = pd.cut(
        current,
        bins=bin_edges,
        include_lowest=True
    )

    # Count observations in each bin.
    reference_counts = reference_bins.value_counts(
        sort=False
    )

    current_counts = current_bins.value_counts(
        sort=False
    )

    # Convert counts to proportions.
    expected = (
        reference_counts / reference_counts.sum()
    ).to_numpy()

    actual = (
        current_counts / current_counts.sum()
    ).to_numpy()

    score = calculate_psi(expected, actual)

    return score


# --------------------------------------------------
# 4. CREATE CATEGORICAL DISTRIBUTIONS
# --------------------------------------------------

def calculate_categorical_psi(
    reference,
    current
):
    """
    Calculate PSI for categorical features.

    Categories are defined by the reference dataset.
    New categories in current data are included as
    an additional category.
    """

    reference = pd.Series(reference).dropna().astype(str)
    current = pd.Series(current).dropna().astype(str)

    if reference.empty or current.empty:
        raise ValueError(
            "Reference and current data must not be empty."
        )

    reference_categories = set(reference.unique())
    current_categories = set(current.unique())

    all_categories = sorted(
        reference_categories | current_categories
    )

    reference_counts = (
        reference.value_counts()
        .reindex(all_categories, fill_value=0)
    )

    current_counts = (
        current.value_counts()
        .reindex(all_categories, fill_value=0)
    )

    expected = (
        reference_counts / reference_counts.sum()
    ).to_numpy()

    actual = (
        current_counts / current_counts.sum()
    ).to_numpy()

    score = calculate_psi(expected, actual)

    return score


# --------------------------------------------------
# 5. RUN A QUICK TEST
# --------------------------------------------------

if __name__ == "__main__":

    expected = [0.20, 0.40, 0.30, 0.10]

    actual = [0.10, 0.20, 0.40, 0.30]

    score = calculate_psi(expected, actual)

    print("PSI Score:", round(score, 4))

    print("Drift Level:", interpret_psi(score))
