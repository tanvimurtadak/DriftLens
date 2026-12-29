
import numpy as np
import pandas as pd


def _validate_intensity(intensity):
    """Ensure intensity is between 0 and 1."""
    if not isinstance(intensity, (int, float)):
        raise TypeError("Intensity must be a number.")

    if not 0 <= intensity <= 1:
        raise ValueError("Intensity must be between 0 and 1.")


def apply_numeric_shift(
    data,
    columns,
    intensity=0.5,
    direction=1,
):
    """
    Shift numerical feature values.

    intensity = 0: no shift
    intensity = 1: shift by two standard deviations
    direction = 1: upward shift
    direction = -1: downward shift
    """
    _validate_intensity(intensity)

    if direction not in (-1, 1):
        raise ValueError("Direction must be 1 or -1.")

    result = data.copy()

    for column in columns:
        if column not in result.columns:
            raise ValueError(f"Column '{column}' not found.")

        if not pd.api.types.is_numeric_dtype(result[column]):
            raise TypeError(f"Column '{column}' must be numeric.")

        standard_deviation = result[column].std()

        if pd.isna(standard_deviation):
            continue

        shift_amount = (
            direction * intensity * 2 * standard_deviation
        )

        result[column] = result[column] + shift_amount

    return result


def inject_missing_values(
    data,
    columns,
    intensity=0.2,
    random_state=42,
):
    """
    Randomly replace values with missing values.

    intensity represents the approximate fraction of rows
    affected in each selected column.
    """
    _validate_intensity(intensity)

    result = data.copy()
    rng = np.random.default_rng(random_state)

    for column in columns:
        if column not in result.columns:
            raise ValueError(f"Column '{column}' not found.")

        number_of_missing = round(len(result) * intensity)

        if number_of_missing == 0:
            continue

        selected_indices = rng.choice(
            result.index.to_numpy(),
            size=number_of_missing,
            replace=False,
        )

        result.loc[selected_indices, column] = np.nan

    return result


def shift_categorical_distribution(
    data,
    column,
    intensity=0.3,
    random_state=42,
):
    """
    Replace a proportion of category values with
    the most frequent category.

    This intentionally changes category frequencies.
    """
    _validate_intensity(intensity)

    if column not in data.columns:
        raise ValueError(f"Column '{column}' not found.")

    result = data.copy()

    if not (
        pd.api.types.is_object_dtype(result[column])
        or isinstance(result[column].dtype, pd.CategoricalDtype)
    ):
        raise TypeError(f"Column '{column}' must be categorical.")

    if result[column].dropna().empty:
        raise ValueError("Cannot shift an entirely missing column.")

    rng = np.random.default_rng(random_state)

    number_to_change = round(len(result) * intensity)

    if number_to_change == 0:
        return result

    mode_value = result[column].mode().iloc[0]

    available_indices = result.index[
        result[column].notna()
    ].to_numpy()

    number_to_change = min(
        number_to_change,
        len(available_indices),
    )

    selected_indices = rng.choice(
        available_indices,
        size=number_to_change,
        replace=False,
    )

    result.loc[selected_indices, column] = mode_value

    return result


def simulate_concept_drift(
    data,
    feature_column="balance",
    target_column="y",
    intensity=0.3,
    random_state=42,
):
    """
    Simulate a change in the feature-target relationship.

    For customers whose selected feature is above its median,
    randomly flip the target label according to intensity.

    This is a synthetic demonstration, not a realistic
    model of actual customer behaviour.
    """
    _validate_intensity(intensity)

    if feature_column not in data.columns:
        raise ValueError(
            f"Feature column '{feature_column}' not found."
        )

    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    result = data.copy()

    if not pd.api.types.is_numeric_dtype(result[feature_column]):
        raise TypeError("Concept drift feature must be numeric.")

    if result[feature_column].dropna().empty:
        raise ValueError("Feature column contains no usable values.")

    target_values = set(result[target_column].dropna().unique())

    if target_values == {"yes", "no"}:
        positive_label = "yes"
        negative_label = "no"
    elif target_values == {0, 1}:
        positive_label = 1
        negative_label = 0
    else:
        raise ValueError(
            "Target must contain either yes/no or 0/1 labels."
        )

    rng = np.random.default_rng(random_state)

    threshold = result[feature_column].median()

    eligible = (
        result[feature_column].notna()
        & (result[feature_column] > threshold)
        & result[target_column].notna()
    )

    flip_mask = (
        eligible
        & (rng.random(len(result)) < intensity)
    )

    positive_mask = (
        flip_mask
        & (result[target_column] == positive_label)
    )

    negative_mask = (
        flip_mask
        & (result[target_column] == negative_label)
    )

    result.loc[positive_mask, target_column] = negative_label
    result.loc[negative_mask, target_column] = positive_label

    return result


def simulate_schema_change(
    data,
    action="drop",
    column="age",
):
    """
    Simulate a schema problem.

    Supported actions:
    - drop: remove an existing column
    - add: add an unexpected column
    """
    result = data.copy()

    if action == "drop":
        if column not in result.columns:
            raise ValueError(f"Column '{column}' not found.")

        result = result.drop(columns=[column])

    elif action == "add":
        if column in result.columns:
            raise ValueError(f"Column '{column}' already exists.")

        result[column] = "unexpected_value"

    else:
        raise ValueError(
            "Action must be either 'drop' or 'add'."
        )

    return result


def create_drift_batch(
    reference,
    scenario,
    intensity=0.5,
    random_state=42,
):
    """
    Create a simulated batch for a selected drift scenario.
    """
    _validate_intensity(intensity)

    if scenario == "numeric":
        return apply_numeric_shift(
            reference,
            columns=["age", "balance"],
            intensity=intensity,
        )

    elif scenario == "missingness":
        return inject_missing_values(
            reference,
            columns=["age", "balance"],
            intensity=intensity,
            random_state=random_state,
        )

    elif scenario == "categorical":
        return shift_categorical_distribution(
            reference,
            column="job",
            intensity=intensity,
            random_state=random_state,
        )

    elif scenario == "concept":
        return simulate_concept_drift(
            reference,
            feature_column="balance",
            target_column="y",
            intensity=intensity,
            random_state=random_state,
        )

    elif scenario == "schema":
        return simulate_schema_change(
            reference,
            action="drop",
            column="age",
        )

    else:
        raise ValueError(
            "Unknown scenario. Choose numeric, missingness, "
            "categorical, concept, or schema."
        )
