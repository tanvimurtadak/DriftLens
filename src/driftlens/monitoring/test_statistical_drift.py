
from pathlib import Path

import pandas as pd

from src.driftlens.monitoring.statistical_tests import (
    calculate_ks_test,
    calculate_chi_square_test,
    interpret_test_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bank-full.csv"
)


def main():

    df = pd.read_csv(DATA_PATH, sep=";")

    # Two simulated batches for demonstration.
    reference = df.iloc[:20000].copy()
    current = df.iloc[20000:30000].copy()

    # Numerical features
    numerical_features = [
        "age",
        "balance",
        "campaign",
        "pdays",
        "previous",
    ]

    print("\n========== KS TEST RESULTS ==========")

    for feature in numerical_features:

        result = calculate_ks_test(
            reference[feature],
            current[feature]
        )

        print(f"\nFeature: {feature}")
        print(f"KS statistic: {result['statistic']:.4f}")
        print(f"P-value: {result['p_value']:.6f}")
        print(interpret_test_result(result))

    # Categorical features
    categorical_features = [
        "job",
        "marital",
        "education",
        "housing",
        "loan",
    ]

    print("\n========== CHI-SQUARE RESULTS ==========")

    for feature in categorical_features:

        result = calculate_chi_square_test(
            reference[feature],
            current[feature]
        )

        print(f"\nFeature: {feature}")
        print(f"Chi-square: {result['statistic']:.4f}")
        print(f"P-value: {result['p_value']:.6f}")
        print(interpret_test_result(result))

        if result["low_expected_count_warning"]:
            print(
                "WARNING: Some expected category counts "
                "are below 5."
            )


if __name__ == "__main__":
    main()
