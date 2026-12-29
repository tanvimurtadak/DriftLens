
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "baseline_model.joblib"
METRICS_PATH = REPORT_DIR / "baseline_metrics.json"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():
    """Load the Bank Marketing dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, sep=";")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 3. PREPARE FEATURES AND TARGET
# --------------------------------------------------

def prepare_data(df):
    """
    Separate features and target.

    Remove duration because it causes target leakage
    for a prediction made before the call.
    """

    df = df.copy()

    X = df.drop(columns=["y", "duration"])
    y = df["y"].map({"no": 0, "yes": 1})

    if y.isna().any():
        raise ValueError("Unexpected values found in target column.")

    return X, y


# --------------------------------------------------
# 4. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def build_pipeline(X):
    """Build preprocessing and Random Forest pipeline."""

    numerical_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    print("\nNumerical features:", numerical_features)
    print("Categorical features:", categorical_features)

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline


# --------------------------------------------------
# 5. SPLIT DATA
# --------------------------------------------------

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

def train_model(pipeline, X_train, y_train):

    print("\nTraining Random Forest model...")

    pipeline.fit(X_train, y_train)

    print("Model training completed!")

    return pipeline


# --------------------------------------------------
# 7. EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(pipeline, X_test, y_test):

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
    }

    print("\n========== MODEL PERFORMANCE ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["no", "yes"],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return metrics


# --------------------------------------------------
# 8. SAVE MODEL AND METRICS
# --------------------------------------------------

def save_artifacts(pipeline, metrics):

    joblib.dump(pipeline, MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel saved at:", MODEL_PATH)
    print("Metrics saved at:", METRICS_PATH)


# --------------------------------------------------
# 9. MAIN FUNCTION
# --------------------------------------------------

def main():

    df = load_data()

    X, y = prepare_data(df)

    pipeline = build_pipeline(X)

    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = train_model(
        pipeline,
        X_train,
        y_train,
    )

    metrics = evaluate_model(
        pipeline,
        X_test,
        y_test,
    )

    save_artifacts(pipeline, metrics)

    print("\n======================================")
    print("DRIFTLENS DAY 3 COMPLETED!")
    print("======================================")


if __name__ == "__main__":
    main()
