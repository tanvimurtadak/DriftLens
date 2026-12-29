
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, chi2_contingency


# --------------------------------------------------
# 1. KOLMOGOROV-SMIRNOV TEST
# --------------------------------------------------

def calculate_ks_test(reference, current, alpha=0.05):
    """
    Compare two numerical distributions using KS test.

    Returns:
        statistic, p_value, drift_detected
    """

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        raise ValueError("Input samples cannot be empty.")

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")

    result = ks_2samp(
        reference,
        current,
        alternative="two-sided",
        method="auto"
    )

    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "drift_detected": bool(result.pvalue < alpha),
    }


# --------------------------------------------------
# 2. CHI-SQUARE TEST
# --------------------------------------------------

def calculate_chi_square_test(
    reference,
    current,
    alpha=0.05
):
    """
    Compare two categorical distributions.

    Uses the Chi-Square test of homogeneity.
    """

    reference = pd.Series(reference).dropna().astype(str)
    current = pd.Series(current).dropna().astype(str)

    if reference.empty or current.empty:
        raise ValueError("Input samples cannot be empty.")

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")

    # Combine all categories from both samples.
    categories = sorted(
        set(reference.unique()) | set(current.unique())
    )

    # Count each category in both datasets.
    reference_counts = (
        reference.value_counts()
        .reindex(categories, fill_value=0)
    )

    current_counts = (
        current.value_counts()
        .reindex(categories, fill_value=0)
    )

    # Each row represents a dataset.
    # Each column represents a category.
    contingency_table = np.array([
        reference_counts.to_numpy(),
        current_counts.to_numpy()
    ])

    if contingency_table.shape[1] < 2:
        raise ValueError(
            "At least two categories are required."
        )

    result = chi2_contingency(
        contingency_table,
        correction=False
    )

    expected_counts = result.expected_freq

    # Check expected frequencies for reliability.
    minimum_expected = float(expected_counts.min())

    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "degrees_of_freedom": int(result.dof),
        "drift_detected": bool(result.pvalue < alpha),
        "minimum_expected_count": minimum_expected,
        "low_expected_count_warning": bool(
            minimum_expected < 5
        ),
    }


# --------------------------------------------------
# 3. INTERPRET RESULTS
# --------------------------------------------------

def interpret_test_result(result):

    if result["drift_detected"]:
        return "DRIFT DETECTED"

    return "NO SIGNIFICANT DRIFT"


# --------------------------------------------------
# 4. QUICK MANUAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    # Numerical example
    reference_ages = [
        25, 28, 30, 32, 35, 37, 40, 42
    ]

    current_ages = [
        45, 48, 50, 52, 55, 57, 60, 62
    ]

    ks_result = calculate_ks_test(
        reference_ages,
        current_ages
    )

    print("\n========== KS TEST ==========")
    print(ks_result)
    print(interpret_test_result(ks_result))

    # Categorical example
    reference_jobs = [
        "management", "management",
        "technician", "technician",
        "student", "student"
    ]

    current_jobs = [
        "management",
        "technician", "technician",
        "technician",
        "student", "student"
    ]

    chi_result = calculate_chi_square_test(
        reference_jobs,
        current_jobs
    )

    print("\n========== CHI-SQUARE TEST ==========")
    print(chi_result)
    print(interpret_test_result(chi_result))
