"""Customer segmentation with K-Means (unsupervised learning)."""

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.src.data.loader import PROJECT_ROOT, load_raw_data
from ml.src.eda import segmentation_charts as charts
from ml.src.preprocessing.pipeline import ID_COLUMN, RANDOM_STATE, clean_data

ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

ADDON_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
CLUSTER_FEATURES = ["tenure", "MonthlyCharges", "addon_services"]

K_RANGE = range(2, 9)       # values of k we evaluate
MIN_SEGMENTS = 3            # business rule: fewer than 3 groups is rarely actionable
MAX_SEGMENTS = 6            # business rule: more than 6 groups is hard to act on
AT_RISK_MULTIPLIER = 1.2    # business rule: churn >= 1.2x overall rate -> "(At Risk)"
SELECTION_RULE = (
    f"Highest silhouette score among k = {MIN_SEGMENTS} to {MAX_SEGMENTS}"
)

# (established customer?, high spender?) -> name. Decided by comparing each
# segment's averages with the averages of ALL customers.
NAME_RULES = {
    (True, True): "High-Value Customers",
    (True, False): "Loyal Budget Customers",
    (False, True): "New High-Spend Customers",
    (False, False): "New Budget Customers",
}


def add_segmentation_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'addon_services': how many of the six add-on services a customer has."""
    df = df.copy()
    df["addon_services"] = (df[ADDON_COLUMNS] == "Yes").sum(axis=1)
    return df


def build_preprocessor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def evaluate_k_values(X_scaled) -> pd.DataFrame:
    """Inertia (elbow) and silhouette score for each candidate k."""
    rows = []
    for k in K_RANGE:
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = kmeans.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "inertia": round(float(kmeans.inertia_), 1),
            "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
        })
    return pd.DataFrame(rows)


def choose_k(scores: pd.DataFrame) -> int:
    allowed = scores[(scores["k"] >= MIN_SEGMENTS) & (scores["k"] <= MAX_SEGMENTS)]
    return int(allowed.loc[allowed["silhouette"].idxmax(), "k"])


def fit_segmentation(X: pd.DataFrame, k: int):
    """Fit scaler + K-Means as one pipeline. Returns (pipeline, labels, scaled data)."""
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X)
    X_scaled = pipeline.named_steps["preprocessor"].transform(X)
    labels = pipeline.named_steps["kmeans"].labels_
    return pipeline, labels, X_scaled


def profile_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Real statistics for each cluster. 'Churn' is used here only to describe segments."""
    grouped = df.groupby("cluster_id")
    profile = grouped.agg(
        customers=("tenure", "count"),
        avg_tenure_months=("tenure", "mean"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
        avg_total_charges=("TotalCharges", "mean"),
        avg_addon_services=("addon_services", "mean"),
        churn_rate_pct=("Churn", "mean"),
    )
    profile["churn_rate_pct"] = profile["churn_rate_pct"] * 100
    profile["share_of_customers_pct"] = profile["customers"] / len(df) * 100
    revenue = grouped["MonthlyCharges"].sum()
    profile["share_of_monthly_revenue_pct"] = revenue / df["MonthlyCharges"].sum() * 100
    return profile.round(2)


def name_segments(profile: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Name each segment by comparing it with the overall customer averages."""
    overall_tenure = df["tenure"].mean()
    overall_monthly = df["MonthlyCharges"].mean()
    overall_churn = df["Churn"].mean() * 100

    names = {}
    for cluster_id, row in profile.iterrows():
        established = bool(row["avg_tenure_months"] >= overall_tenure)
        high_spend = bool(row["avg_monthly_charges"] >= overall_monthly)
        name = NAME_RULES[(established, high_spend)]
        if row["churn_rate_pct"] >= overall_churn * AT_RISK_MULTIPLIER:
            name += " (At Risk)"
        names[cluster_id] = name

    counts = pd.Series(names).value_counts()
    return {
        cid: (f"{name} #{cid}" if counts[name] > 1 else name)  # keep names unique
        for cid, name in names.items()
    }


def describe_segments(profile: pd.DataFrame) -> list[str]:
    """One sentence per segment, built only from computed values."""
    lines = []
    ordered = profile.sort_values("share_of_monthly_revenue_pct", ascending=False)
    for _, row in ordered.iterrows():
        lines.append(
            f"{row['segment_name']}: {int(row['customers'])} customers "
            f"({row['share_of_customers_pct']}% of customers, "
            f"{row['share_of_monthly_revenue_pct']}% of monthly revenue); "
            f"average tenure {row['avg_tenure_months']} months, "
            f"average monthly charge ${row['avg_monthly_charges']}, "
            f"churn rate {row['churn_rate_pct']}%."
        )
    return lines


def save_artifacts(pipeline, k, scores, profile, names) -> tuple:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    model_path = ARTIFACTS_DIR / f"segmentation_model_{version}.joblib"
    metadata_path = ARTIFACTS_DIR / f"segmentation_model_{version}.json"

    joblib.dump(pipeline, model_path)
    metadata = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "KMeans",
        "n_clusters": k,
        "features": CLUSTER_FEATURES,
        "selection_rule": SELECTION_RULE,
        "at_risk_multiplier": AT_RISK_MULTIPLIER,
        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "k_scores": json.loads(scores.to_json(orient="records")),
        "segment_names": {str(cid): name for cid, name in names.items()},
        "segment_profile": json.loads(profile.reset_index().to_json(orient="records")),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return model_path, metadata_path


def main() -> None:
    raw = load_raw_data()
    df, _ = clean_data(raw)
    df = add_segmentation_features(df)
    X = df[CLUSTER_FEATURES]

    print("Features used for clustering:", CLUSTER_FEATURES)
    print(X.describe().round(2).to_string())

    scores = evaluate_k_values(build_preprocessor().fit_transform(X))
    print("\n=== CHOOSING THE NUMBER OF SEGMENTS ===")
    print(scores.to_string(index=False))
    k = choose_k(scores)
    print(f"\nChosen k = {k}")
    print(f"Rule: {SELECTION_RULE}")

    pipeline, labels, X_scaled = fit_segmentation(X, k)
    df["cluster_id"] = labels

    profile = profile_segments(df)
    names = name_segments(profile, df)
    profile["segment_name"] = profile.index.map(names)

    print("\n=== SEGMENT PROFILES ===")
    print(profile.set_index("segment_name").T.to_string())

    print("\n=== SEGMENT DESCRIPTIONS (generated from the numbers above) ===")
    for line in describe_segments(profile):
        print("-", line)

    # Customer -> segment table (will become the customer_segments DB table)
    assignments = pd.DataFrame({
        ID_COLUMN: raw.loc[df.index, ID_COLUMN].values,
        "cluster_id": df["cluster_id"].values,
        "segment_name": df["cluster_id"].map(names).values,
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    assignments_path = OUTPUT_DIR / "customer_segments.csv"
    assignments.to_csv(assignments_path, index=False)

    # Charts
    profile_table = profile.reset_index()
    figures = {
        "elbow_curve": charts.elbow_chart(scores),
        "silhouette_scores": charts.silhouette_chart(scores),
        "segment_sizes": charts.segment_size_chart(profile_table),
        "segment_comparison": charts.segment_comparison_chart(profile_table),
        "segment_scatter": charts.cluster_scatter(X_scaled, assignments["segment_name"]),
    }
    chart_dir = OUTPUT_DIR / "segmentation"
    chart_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.write_html(chart_dir / f"{name}.html")

    model_path, metadata_path = save_artifacts(pipeline, k, scores, profile, names)
    print("\n=== SAVED ===")
    for path in (assignments_path, chart_dir, model_path, metadata_path):
        print(path)


if __name__ == "__main__":
    main()