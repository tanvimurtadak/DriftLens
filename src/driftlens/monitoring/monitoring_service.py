
import pandas as pd

from src.driftlens.monitoring.psi import (
    calculate_numerical_psi,
    calculate_categorical_psi,
    interpret_psi,
)

from src.driftlens.monitoring.statistical_tests import (
    calculate_ks_test,
    calculate_chi_square_test,
)


NUMERIC_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

# Alert when missing values increase by at least
# 5 percentage points compared with reference data.
MISSINGNESS_ALERT_THRESHOLD = 0.05


def calculate_missing_rate(data, feature):
    """Calculate the proportion of missing values in a feature."""

    if len(data) == 0:
        return 0.0

    return float(data[feature].isna().mean())


def monitor_batch(reference, current, minimum_records=30):

    if len(current) < minimum_records:
        raise ValueError(
            f"At least {minimum_records} records are required "
            "for monitoring."
        )

    results = {
        "record_count": len(current),
        "features": {},
        "alerts": [],
        "skipped_tests": [],
        "missingness_threshold": MISSINGNESS_ALERT_THRESHOLD,
    }

    def check_missingness(feature):
        """Compare missing-value rates between reference and current data."""

        reference_rate = calculate_missing_rate(reference, feature)
        current_rate = calculate_missing_rate(current, feature)

        difference = current_rate - reference_rate

        results["features"][feature].update({
            "reference_missing_rate": reference_rate,
            "current_missing_rate": current_rate,
            "missingness_difference": float(difference),
            "missingness_drift_detected": bool(
                difference >= MISSINGNESS_ALERT_THRESHOLD
            ),
        })

        if difference >= MISSINGNESS_ALERT_THRESHOLD:
            results["alerts"].append({
                "feature": feature,
                "reason": "Missing-value rate increased",
                "reference_missing_rate": reference_rate,
                "current_missing_rate": current_rate,
                "missingness_difference": float(difference),
            })

    # ==========================================
    # NUMERICAL FEATURES
    # ==========================================

    for feature in NUMERIC_FEATURES:

        if feature not in reference.columns:
            continue

        if feature not in current.columns:
            continue

        results["features"][feature] = {
            "feature_type": "numerical",
        }

        # Check missingness BEFORE dropping missing values.
        check_missingness(feature)

        reference_values = pd.to_numeric(
            reference[feature],
            errors="coerce",
        ).dropna()

        current_values = pd.to_numeric(
            current[feature],
            errors="coerce",
        ).dropna()

        if len(reference_values) < 2 or len(current_values) < 2:
            results["skipped_tests"].append({
                "feature": feature,
                "reason": "Insufficient numerical observations",
            })
            continue

        psi = calculate_numerical_psi(
            reference_values,
            current_values,
            bins=10,
        )

        ks_result = calculate_ks_test(
            reference_values,
            current_values,
        )

        severity = interpret_psi(psi)

        results["features"][feature].update({
            "psi": float(psi),
            "psi_severity": severity,
            "ks_statistic": float(ks_result["statistic"]),
            "ks_p_value": float(ks_result["p_value"]),
            "ks_drift_detected": bool(
                ks_result["drift_detected"]
            ),
        })

        if psi > 0.25 or ks_result["drift_detected"]:
            results["alerts"].append({
                "feature": feature,
                "reason": "Numerical distribution change detected",
                "psi": float(psi),
                "ks_p_value": float(ks_result["p_value"]),
            })

    # ==========================================
    # CATEGORICAL FEATURES
    # ==========================================

    for feature in CATEGORICAL_FEATURES:

        if feature not in reference.columns:
            continue

        if feature not in current.columns:
            continue

        results["features"][feature] = {
            "feature_type": "categorical",
        }

        # Check missingness BEFORE dropping missing values.
        check_missingness(feature)

        reference_values = reference[feature].dropna()
        current_values = current[feature].dropna()

        if reference_values.empty or current_values.empty:
            results["skipped_tests"].append({
                "feature": feature,
                "reason": "No usable categorical observations",
            })
            continue

        psi = calculate_categorical_psi(
            reference_values,
            current_values,
        )

        severity = interpret_psi(psi)

        combined_categories = set(
            reference_values.unique()
        ).union(
            set(current_values.unique())
        )

        if len(combined_categories) < 2:

            results["features"][feature].update({
                "psi": float(psi),
                "psi_severity": severity,
                "chi_square_statistic": None,
                "chi_square_p_value": None,
                "chi_square_drift_detected": False,
                "chi_square_status": "skipped",
                "skip_reason": "At least two categories are required.",
            })

            results["skipped_tests"].append({
                "feature": feature,
                "reason": "Chi-square skipped: only one category exists.",
            })

            if psi > 0.25:
                results["alerts"].append({
                    "feature": feature,
                    "reason": "Categorical PSI indicates distribution change",
                    "psi": float(psi),
                })

            continue

        chi_result = calculate_chi_square_test(
            reference_values,
            current_values,
        )

        results["features"][feature].update({
            "psi": float(psi),
            "psi_severity": severity,
            "chi_square_statistic": float(
                chi_result["statistic"]
            ),
            "chi_square_p_value": float(
                chi_result["p_value"]
            ),
            "chi_square_drift_detected": bool(
                chi_result["drift_detected"]
            ),
            "chi_square_status": "completed",
            "low_expected_count_warning": bool(
                chi_result["low_expected_count_warning"]
            ),
        })

        if psi > 0.25 or chi_result["drift_detected"]:
            results["alerts"].append({
                "feature": feature,
                "reason": "Categorical distribution change detected",
                "psi": float(psi),
                "chi_square_p_value": float(
                    chi_result["p_value"]
                ),
            })

    # ==========================================
    # FINAL MONITORING STATUS
    # ==========================================

    results["alert_count"] = len(results["alerts"])

    results["status"] = (
        "drift_detected"
        if results["alert_count"] > 0
        else "no_drift_detected"
    )

    return results
