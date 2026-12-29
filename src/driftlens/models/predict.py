
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "models" / "baseline_model.joblib"


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run train.py first."
        )

    return joblib.load(MODEL_PATH)


def predict_customer(model):

    # Example customer data.
    # Do not include target column y or duration.

    customer = pd.DataFrame([
        {
            "age": 35,
            "job": "management",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": 1500,
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "day": 15,
            "month": "may",
            "campaign": 2,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown",
        }
    ])

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1]

    print("\n========== CUSTOMER PREDICTION ==========")

    print(
        "Predicted subscription:",
        "yes" if prediction == 1 else "no"
    )

    print(
        f"Probability of subscription: {probability:.4f}"
    )


def main():

    model = load_model()

    print("Saved model loaded successfully!")

    predict_customer(model)


if __name__ == "__main__":
    main()
