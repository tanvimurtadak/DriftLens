
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"


def inspect_dataset():

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH, sep=";")

    print("\n========== DATASET INFORMATION ==========")

    # Number of rows and columns
    print("\nDataset Shape:")
    print(df.shape)

    # First five records
    print("\nFirst Five Records:")
    print(df.head())

    # Column information
    print("\nColumn Information:")
    df.info()

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    # Numerical columns
    print("\nNumerical Columns:")
    print(df.select_dtypes(include="number").columns.tolist())

    # Categorical columns
    print("\nCategorical Columns:")
    print(
        df.select_dtypes(include=["object", "category"])
        .columns.tolist()
    )

    # Target distribution
    print("\nTarget Distribution:")

    print(df["y"].value_counts())

    print("\nTarget Distribution Percentage:")

    print(
        df["y"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    inspect_dataset()
