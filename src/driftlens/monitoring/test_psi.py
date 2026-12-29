
from pathlib import Path

import pandas as pd

from src.driftlens.monitoring.psi import (
    calculate_numerical_psi,
    calculate_categorical_psi,
    interpret_psi,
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

    # Create two batches for an initial experiment.
    # These are simulated batches, not actual production data.

    reference = df.iloc[:20000].copy()

    current = df.iloc[20000:30000].copy()

    numerical_features = [
        "age",
        "balance",
        "campaign",
        "pdays",
        "previous",
    ]

    categorical_features = [
        "job",
        "marital",
        "education",
        "housing",
        "loan",
    ]

    print("\n========== NUMERICAL FEATURE PSI ==========")

    for feature in numerical_features:

        
        print(f"\nChecking feature: {feature}")
        
        print("Reference unique values:",
              reference[feature].nunique())
        
        print("Current unique values:",
              current[feature].nunique())
        
        score = calculate_numerical_psi(
             reference[feature],
            current[feature]
        )
        
        print(f"{feature}: {score:.4f}")

    for feature in categorical_features:

        score = calculate_categorical_psi(
            reference[feature],
            current[feature]
        )

        print(
            f"{feature}: {score:.4f} "
            f"({interpret_psi(score)})"
        )


if __name__ == "__main__":
    main()
