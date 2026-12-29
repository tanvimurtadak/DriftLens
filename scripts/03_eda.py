
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

REPORT_DIR = PROJECT_ROOT / "reports"
PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_data():
    """Load the Bank Marketing dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, sep=";")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 3. BASIC DATASET ANALYSIS
# --------------------------------------------------

def basic_analysis(df):
    """Generate basic dataset information."""

    report = []

    report.append("========== DRIFTLENS EDA REPORT ==========\n")

    report.append("\n1. DATASET SHAPE")
    report.append(str(df.shape))

    report.append("\n2. COLUMN NAMES")
    report.append(str(df.columns.tolist()))

    report.append("\n3. DATA TYPES")
    report.append(str(df.dtypes))

    report.append("\n4. MISSING VALUES")
    report.append(str(df.isnull().sum()))

    report.append("\n5. DUPLICATE ROWS")
    report.append(str(df.duplicated().sum()))

    report.append("\n6. STATISTICAL SUMMARY")
    report.append(str(df.describe(include="all")))

    report_text = "\n".join(report)

    print(report_text)

    report_path = REPORT_DIR / "eda_summary.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report_text)

    print("\nEDA summary saved:", report_path)


# --------------------------------------------------
# 4. TARGET DISTRIBUTION
# --------------------------------------------------

def analyze_target(df):
    """Analyze the distribution of the target column."""

    print("\n========== TARGET DISTRIBUTION ==========")

    print(df["y"].value_counts())

    print("\nTarget percentages:")

    print(
        df["y"].value_counts(normalize=True).mul(100).round(2)
    )

    plt.figure(figsize=(7, 5))

    df["y"].value_counts().plot(
        kind="bar",
        rot=0
    )

    plt.title("Target Distribution")
    plt.xlabel("Subscription")
    plt.ylabel("Number of Customers")
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "target_distribution.png")
    plt.close()


# --------------------------------------------------
# 5. NUMERICAL FEATURE ANALYSIS
# --------------------------------------------------

def analyze_numerical_features(df):
    """Analyze numerical columns."""

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    print("\nNumerical columns:")
    print(numerical_columns)

    for column in numerical_columns:

        plt.figure(figsize=(7, 5))

        df[column].hist(bins=30)

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{column}_distribution.png"
        )

        plt.close()


# --------------------------------------------------
# 6. CATEGORICAL FEATURE ANALYSIS
# --------------------------------------------------

def analyze_categorical_features(df):
    """Analyze categorical columns."""

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    print("\nCategorical columns:")
    print(categorical_columns)

    for column in categorical_columns:

        print(f"\nTop categories in {column}:")

        print(df[column].value_counts().head(10))

        # Skip high-cardinality plots to keep charts readable.
        if df[column].nunique() > 15:
            continue

        plt.figure(figsize=(9, 5))

        df[column].value_counts().plot(
            kind="bar",
            rot=45
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{column}_distribution.png"
        )

        plt.close()


# --------------------------------------------------
# 7. CORRELATION ANALYSIS
# --------------------------------------------------

def analyze_correlation(df):
    """Generate a numerical feature correlation heatmap."""

    numerical_df = df.select_dtypes(
        include="number"
    )

    correlation = numerical_df.corr()

    plt.figure(figsize=(10, 8))

    plt.imshow(correlation, aspect="auto")

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Numerical Feature Correlation")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "correlation_heatmap.png")

    plt.close()

    print("\nCorrelation matrix:")
    print(correlation.round(2))


# --------------------------------------------------
# 8. LEAKAGE CHECK
# --------------------------------------------------

def check_data_leakage(df):
    """
    Identify duration as a feature to exclude
    from the prediction model.
    """

    print("\n========== DATA LEAKAGE CHECK ==========")

    if "duration" in df.columns:

        print(
            "IMPORTANT: 'duration' will be excluded "
            "from model training."
        )

        print(
            "Reason: call duration is only known "
            "after the call has happened."
        )


# --------------------------------------------------
# 9. MAIN FUNCTION
# --------------------------------------------------

def main():

    df = load_data()

    basic_analysis(df)

    analyze_target(df)

    analyze_numerical_features(df)

    analyze_categorical_features(df)

    analyze_correlation(df)

    check_data_leakage(df)

    print("\n======================================")
    print("DRIFTLENS DAY 2 EDA COMPLETED!")
    print("======================================")

    print("\nReports saved in:", REPORT_DIR)
    print("Plots saved in:", PLOT_DIR)


if __name__ == "__main__":
    main()
