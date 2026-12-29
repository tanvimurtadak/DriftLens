
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. PREPARE DOMAIN DATA
# --------------------------------------------------

def prepare_domain_data(reference, current):

    reference = reference.copy()
    current = current.copy()

    # Remove target and duration.
    # We only want to compare input feature distributions.

    reference = reference.drop(
        columns=["y", "duration"],
        errors="ignore"
    )

    current = current.drop(
        columns=["y", "duration"],
        errors="ignore"
    )

    # Both datasets must have identical feature columns.
    if set(reference.columns) != set(current.columns):
        raise ValueError(
            "Reference and current columns do not match."
        )

    current = current[reference.columns]

    # Assign domain labels.
    reference["domain"] = 0
    current["domain"] = 1

    combined = pd.concat(
        [reference, current],
        ignore_index=True
    )

    X = combined.drop(columns=["domain"])
    y = combined["domain"]

    return X, y


# --------------------------------------------------
# 2. BUILD CLASSIFIER
# --------------------------------------------------

def build_domain_classifier(X):

    numerical_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return pipeline


# --------------------------------------------------
# 3. TRAIN DOMAIN CLASSIFIER
# --------------------------------------------------

def train_domain_classifier(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = build_domain_classifier(X)

    print("\nTraining domain classifier...")

    model.fit(X_train, y_train)

    print("Domain classifier training completed!")

    return model, X_test, y_test


# --------------------------------------------------
# 4. EVALUATE DOMAIN CLASSIFIER
# --------------------------------------------------

def evaluate_domain_classifier(
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    print("\n========== DOMAIN CLASSIFIER RESULTS ==========")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    if 0.45 <= auc <= 0.55:
        print("Interpretation: Difficult to distinguish domains.")

    elif auc < 0.70:
        print("Interpretation: Some domain differences.")

    elif auc < 0.85:
        print("Interpretation: Noticeable domain differences.")

    else:
        print("Interpretation: Strong domain differences.")

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(auc)
    }


# --------------------------------------------------
# 5. FEATURE IMPORTANCE
# --------------------------------------------------

def get_feature_importance(model):

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\n========== TOP 15 DOMAIN FEATURES ==========")

    print(importance_df.head(15).to_string(index=False))

    return importance_df


# --------------------------------------------------
# 6. COMPLETE MONITORING FUNCTION
# --------------------------------------------------

def detect_domain_drift(reference, current):

    X, y = prepare_domain_data(
        reference,
        current
    )

    model, X_test, y_test = train_domain_classifier(
        X,
        y
    )

    metrics = evaluate_domain_classifier(
        model,
        X_test,
        y_test
    )

    importance_df = get_feature_importance(model)

    return {
        "model": model,
        "metrics": metrics,
        "feature_importance": importance_df
    }
