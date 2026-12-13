"""Choosing features, profiling, naming and describing segments. Pure pandas."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from backend.app.core.exceptions import BadRequestError
from backend.app.utils import analysis
from ml.src.preprocessing.pipeline import RANDOM_STATE

MAX_FEATURES = 8
MIN_DISTINCT = 6              # numeric columns with fewer distinct values look like flags
DUPLICATE_CORRELATION = 0.8   # a column this correlated with an earlier one adds little
AT_RISK_MULTIPLIER = 1.2      # business rule, not a statistical standard
TRAIT_Z = 0.5                 # how far from the overall average counts as "high" or "low"
SCATTER_POINTS = 1500

# (established customer?, high spender?) -> name; decided by comparing averages with ALL customers
NAME_RULES = {
    (True, True): "High-Value Customers",
    (True, False): "Loyal Budget Customers",
    (False, True): "New High-Spend Customers",
    (False, False): "New Budget Customers",
}


def choose_features(df, id_column, target_column, requested) -> tuple[list[str], dict[str, str]]:
    """Return (features to cluster on, {dropped column: reason})."""
    numeric = analysis.numeric_features(df, id_column, target_column)
    dropped: dict[str, str] = {}

    if requested:
        unusable = [c for c in requested if c not in numeric]
        if unusable:
            raise BadRequestError(f"These are not usable numeric feature columns: {unusable}")
        features = list(dict.fromkeys(requested))
    else:
        features = []
        for column in (c for c in numeric if df[c].nunique(dropna=True) >= MIN_DISTINCT):
            twin = next((k for k in features if abs(df[column].corr(df[k])) >= DUPLICATE_CORRELATION), None)
            if twin:
                dropped[column] = f"highly correlated with '{twin}', so it would count the same information twice"
            else:
                features.append(column)
        features = features[:MAX_FEATURES]

    if len(features) < 2:
        raise BadRequestError(
            "Segmentation needs at least 2 numeric columns with several distinct values. "
            "Choose them explicitly with the 'features' field."
        )
    return features, dropped


def profile_segments(df: pd.DataFrame, features: list[str], y: pd.Series | None) -> pd.DataFrame:
    """Real statistics per cluster. The target (if any) only DESCRIBES segments."""
    detected = analysis.detect_columns(df)
    columns = list(dict.fromkeys(features + list(detected.values())))

    grouped = df.groupby("cluster_id")
    profile = grouped.size().to_frame("customers")
    profile["share_of_customers_pct"] = profile["customers"] / len(df) * 100
    for column in columns:
        profile[f"avg_{column}"] = grouped[column].mean()
    if "monthly_charges" in detected:
        charges = detected["monthly_charges"]
        profile["share_of_monthly_revenue_pct"] = grouped[charges].sum() / df[charges].sum() * 100
    if y is not None:
        profile["churn_rate_pct"] = y.groupby(df["cluster_id"]).mean() * 100
    return profile.round(2)


def name_segments(profile, df, detected, y, features) -> dict[int, str]:
    overall_churn = y.mean() * 100 if y is not None else None
    use_rules = "tenure" in detected and "monthly_charges" in detected

    names = {}
    for cluster_id, row in profile.iterrows():
        if use_rules:
            tenure, charges = detected["tenure"], detected["monthly_charges"]
            established = bool(row[f"avg_{tenure}"] >= df[tenure].mean())
            high_spend = bool(row[f"avg_{charges}"] >= df[charges].mean())
            name = NAME_RULES[(established, high_spend)]
        else:
            traits = []
            for column in features:
                spread = df[column].std()
                if not spread:
                    continue
                z = (row[f"avg_{column}"] - df[column].mean()) / spread
                if z >= TRAIT_Z:
                    traits.append(f"high {column}")
                elif z <= -TRAIT_Z:
                    traits.append(f"low {column}")
            name = f"Segment {int(cluster_id) + 1}: " + (", ".join(traits) or "average profile")

        if overall_churn is not None and row["churn_rate_pct"] >= overall_churn * AT_RISK_MULTIPLIER:
            name += " (At Risk)"
        names[int(cluster_id)] = name

    counts = pd.Series(names).value_counts()
    return {cid: (f"{name} #{cid + 1}" if counts[name] > 1 else name) for cid, name in names.items()}


def describe_segments(segments: list[dict]) -> list[str]:
    """One sentence per segment, built only from its computed values."""
    lines = []
    for s in sorted(segments, key=lambda item: item["customers"], reverse=True):
        text = f"{s['segment_name']}: {s['customers']} customers ({s['share_of_customers_pct']}% of customers"
        if "share_of_monthly_revenue_pct" in s:
            text += f", {s['share_of_monthly_revenue_pct']}% of monthly revenue"
        text += ")"
        averages = [f"average {key[4:]} {value}" for key, value in s.items() if key.startswith("avg_")]
        if averages:
            text += "; " + ", ".join(averages)
        if "churn_rate_pct" in s:
            text += f"; churn rate {s['churn_rate_pct']}%"
        lines.append(text + ".")
    return lines


def scatter_sample(X_scaled, segment_names: pd.Series) -> tuple[list[dict], float]:
    """Project the scaled features onto 2 axes (PCA) and sample points for plotting."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    rng = np.random.default_rng(RANDOM_STATE)
    chosen = np.sort(rng.choice(len(coords), size=min(len(coords), SCATTER_POINTS), replace=False))
    labels = segment_names.to_numpy()
    points = [
        {"x": round(float(coords[i, 0]), 3), "y": round(float(coords[i, 1]), 3), "segment": str(labels[i])}
        for i in chosen
    ]
    return points, round(float(pca.explained_variance_ratio_.sum() * 100), 1)