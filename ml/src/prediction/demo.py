"""Try the predictor: one high-risk-looking customer, one loyal-looking, and a bulk run."""

from ml.src.data.loader import PROJECT_ROOT, load_raw_data
from ml.src.prediction.predictor import ChurnPredictor

# Modelled on a real row of the dataset (a customer who churned)
HIGH_RISK_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.70, "TotalCharges": 151.65,
}

# An invented long-term customer on a two-year plan
LOYAL_CUSTOMER = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
    "tenure": 60, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
    "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 55.0, "TotalCharges": 3300.0,
}


def show(title: str, result: dict) -> None:
    print(f"--- {title} ---")
    print(f"Model version: {result['model_version']}")
    print(f"Churn probability: {result['churn_probability']}")
    print(f"Predicted class: {result['predicted_class']} (1 = will churn)")
    print(f"Risk category: {result['risk_category']}")
    for factor in result.get("top_factors", []):
        print(f"  * {factor['feature']} = {factor['customer_value']} "
              f"(typical: {factor['typical_value']}) -> "
              f"{factor['direction']} ({factor['effect_pct_points']:+} points)")
    print()


def main() -> None:
    predictor = ChurnPredictor()

    show("High-risk looking customer", predictor.predict_one(HIGH_RISK_CUSTOMER))
    show("Loyal looking customer", predictor.predict_one(LOYAL_CUSTOMER))

    print("--- Invalid input test (missing columns) ---")
    try:
        predictor.predict_one({"tenure": 5})
    except ValueError as error:
        print("Caught expected error:", error)
    print()

    print("--- Bulk prediction (first 200 customers, target column removed) ---")
    upload = load_raw_data().head(200).drop(columns=["Churn"])
    report = predictor.predict_bulk(upload)
    print(report["risk_category"].value_counts().to_string())
    print(report.head().to_string())

    output_path = PROJECT_ROOT / "data" / "processed" / "sample_predictions.csv"
    report.to_csv(output_path, index=False)
    print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    main()