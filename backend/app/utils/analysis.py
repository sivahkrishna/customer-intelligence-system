"""Generic exploratory analysis. Pure pandas: no database, no HTTP.
Every analysis appears only when the columns it needs exist."""

import re

import numpy as np
import pandas as pd

MIN_GROUP_SIZE = 30          # ignore tiny groups when writing insights
MAX_CATEGORY_VALUES = 50     # columns with more distinct values are treated as IDs/free text
LOW_CARDINALITY = 5          # numeric columns with this few values also get category tables
MAX_NUMERIC_COLUMNS = 20
STRONG_CORRELATION = 0.7
HISTOGRAM_BINS = 20

POSITIVE_TOKENS = {
    "yes", "y", "true", "1", "churn", "churned", "left", "exited",
    "attrited", "attrited customer", "cancelled", "canceled",
}
# Column-name hints, matched after lowercasing and removing spaces, underscores and dashes
COLUMN_HINTS = {
    "age": {"age", "customerage"},
    "tenure": {"tenure", "tenuremonths", "customertenure"},
    "monthly_charges": {"monthlycharges", "monthlycharge", "monthlyfee", "monthlyspend"},
    "total_revenue": {"totalcharges", "totalrevenue", "revenue", "totalspend"},
}
AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]
AGE_LABELS = ["Under 25", "25-34", "35-44", "45-54", "55-64", "65+"]


def _num(value) -> float | None:
    return None if pd.isna(value) else round(float(value), 2)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def feature_columns(df: pd.DataFrame, id_column: str | None, target_column: str | None) -> list[str]:
    return [c for c in df.columns if c not in (id_column, target_column)]


def numeric_features(df, id_column, target_column) -> list[str]:
    return [c for c in feature_columns(df, id_column, target_column) if _is_numeric(df[c])]


def categorical_features(df, id_column, target_column) -> list[str]:
    """Text columns, plus numeric columns with very few distinct values (like a 0/1 flag)."""
    result = []
    for column in feature_columns(df, id_column, target_column):
        distinct = df[column].nunique(dropna=True)
        if distinct < 2 or distinct > MAX_CATEGORY_VALUES:
            continue
        if not _is_numeric(df[column]) or distinct <= LOW_CARDINALITY:
            result.append(column)
    return result


def detect_columns(df: pd.DataFrame) -> dict[str, str]:
    """Find well-known columns by name. Returns {role: column_name} for those present."""
    found = {}
    for role, hints in COLUMN_HINTS.items():
        for column in df.columns:
            normalized = re.sub(r"[^a-z0-9]", "", str(column).lower())
            if normalized in hints and _is_numeric(df[column]):
                found[role] = str(column)
                break
    return found


# ---------- target handling ----------

def positive_class(series: pd.Series) -> tuple:
    """Which of the two classes counts as 'churned'? Returns (label, how it was decided)."""
    values = series.dropna().unique().tolist()
    if len(values) != 2:
        raise ValueError("The target column must have exactly 2 classes.")
    recognised = [v for v in values if str(v).strip().lower() in POSITIVE_TOKENS]
    if len(recognised) == 1:
        return recognised[0], "recognised label"
    return series.value_counts().idxmin(), "less frequent class (no recognised label)"


def target_binary(df: pd.DataFrame, target_column: str | None):
    """Return (0/1 series with NaN kept for blanks, info dict), or (None, None) without a target."""
    if not target_column:
        return None, None
    label, how = positive_class(df[target_column])
    y = (df[target_column] == label).astype(float).where(df[target_column].notna())
    return y, {"column": target_column, "positive_class": str(label), "decided_by": how}


# ---------- tables ----------

def group_table(group: pd.Series, y: pd.Series | None = None, sort_by_size: bool = False) -> list[dict]:
    """Customers per group (and churn rate per group when a 0/1 target is given)."""
    data = {"group": group}
    if y is not None:
        data["y"] = y
    frame = pd.DataFrame(data).dropna()
    if frame.empty:
        return []
    grouped = frame.groupby("group", observed=True)
    table = grouped.size().to_frame("customers")
    table["pct"] = (table["customers"] / len(frame) * 100).round(1)
    if y is not None:
        table["churned"] = grouped["y"].sum()
        table["churn_rate_pct"] = (table["churned"] / table["customers"] * 100).round(1)
    if sort_by_size:
        table = table.sort_values("customers", ascending=False)

    rows = []
    for value, row in table.iterrows():
        item = {"value": str(value), "customers": int(row["customers"]), "pct": float(row["pct"])}
        if y is not None:
            item["churned"] = int(row["churned"])
            item["churn_rate_pct"] = float(row["churn_rate_pct"])
        rows.append(item)
    return rows


def quantile_groups(series: pd.Series, q: int = 4) -> pd.Series:
    """Split a numeric column into q equal-sized groups labelled with their real value ranges."""
    codes = pd.qcut(series, q=q, labels=False, duplicates="drop")
    labels = {
        code: f"{series[codes == code].min():g} to {series[codes == code].max():g}"
        for code in sorted(codes.dropna().unique())
    }
    ordered = [labels[code] for code in sorted(labels)]
    return pd.Series(pd.Categorical(codes.map(labels), categories=ordered, ordered=True), index=series.index)


# ---------- the analyses ----------

def overview(df: pd.DataFrame, id_column: str | None, target_column: str | None) -> dict:
    detected = detect_columns(df)
    metrics = {
        "total_customers": int(len(df)),
        "total_features": len(feature_columns(df, id_column, target_column)),
    }
    if "age" in detected:
        metrics["average_age"] = _num(df[detected["age"]].mean())
    if "tenure" in detected:
        metrics["average_tenure"] = _num(df[detected["tenure"]].mean())
    if "monthly_charges" in detected:
        metrics["average_monthly_charges"] = _num(df[detected["monthly_charges"]].mean())
    if "total_revenue" in detected:
        metrics["total_revenue"] = _num(df[detected["total_revenue"]].sum())

    y, target_info = target_binary(df, target_column)
    if y is not None:
        metrics["churned_customers"] = int(y.sum())
        metrics["churn_rate_pct"] = _num(y.mean() * 100)
    return {"metrics": metrics, "detected_columns": detected, "target": target_info}


def numeric_summary(df, id_column, target_column) -> dict:
    result = {}
    for column in numeric_features(df, id_column, target_column):
        s = df[column]
        result[column] = {
            "mean": _num(s.mean()), "median": _num(s.median()), "std": _num(s.std()),
            "min": _num(s.min()), "max": _num(s.max()), "missing_count": int(s.isna().sum()),
        }
    return result


def categorical_summary(df, id_column, target_column) -> dict:
    y, _ = target_binary(df, target_column)
    return {
        column: group_table(df[column], y, sort_by_size=True)
        for column in categorical_features(df, id_column, target_column)
    }


def business_analysis(df, id_column, target_column) -> dict:
    """Group-based views. Contract and payment-method analyses come from categorical_summary."""
    y, _ = target_binary(df, target_column)
    detected = detect_columns(df)
    result = {}
    if "tenure" in detected:
        result["tenure_groups"] = group_table(quantile_groups(df[detected["tenure"]]), y)
    if "age" in detected:
        ages = pd.cut(df[detected["age"]], bins=AGE_BINS, labels=AGE_LABELS, right=False)
        result["age_groups"] = group_table(ages, y)
    if "monthly_charges" in detected:
        charges = df[detected["monthly_charges"]]
        result["monthly_charge_groups"] = group_table(quantile_groups(charges), y)
        total = charges.sum()
        shares = charges.groupby(quantile_groups(charges), observed=True).sum() / total * 100
        result["monthly_revenue_share_by_charge_group_pct"] = [
            {"value": str(group), "share_pct": round(float(share), 1)} for group, share in shares.items()
        ]
    return result


def correlation(df, id_column, target_column) -> dict:
    columns = numeric_features(df, id_column, target_column)[:30]
    frame = df[columns].copy()
    y, info = target_binary(df, target_column)
    if y is not None:
        frame[target_column] = y
    corr = frame.corr(numeric_only=True)
    names = list(corr.columns)

    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = corr.iloc[i, j]
            if pd.notna(value) and abs(value) >= STRONG_CORRELATION:
                pairs.append({"feature_a": names[i], "feature_b": names[j], "correlation": round(float(value), 2)})

    with_target = []
    if y is not None:
        series = corr[target_column].drop(target_column).dropna()
        with_target = [
            {"feature": str(feature), "correlation": round(float(value), 2)}
            for feature, value in series.sort_values(key=abs, ascending=False).items()
        ]
    return {
        "columns": [str(n) for n in names],
        "matrix": [[_num(v) for v in row] for row in corr.values],
        "strong_pairs": pairs,
        "with_target": with_target,
    }


def _box_stats(values: pd.Series) -> dict:
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = int(((values < lower) | (values > upper)).sum())
    return {
        "min": _num(values.min()), "q1": _num(q1), "median": _num(median), "q3": _num(q3),
        "max": _num(values.max()), "iqr": _num(iqr),
        "lower_fence": _num(lower), "upper_fence": _num(upper), "outlier_count": outliers,
    }


def distributions(df, id_column, target_column) -> dict:
    result = {}
    for column in numeric_features(df, id_column, target_column)[:MAX_NUMERIC_COLUMNS]:
        values = df[column].dropna()
        if values.empty:
            continue
        counts, edges = np.histogram(values, bins=HISTOGRAM_BINS)
        result[column] = {
            "histogram": {
                "bin_edges": [round(float(e), 2) for e in edges],
                "counts": [int(c) for c in counts],
            },
            "box": _box_stats(values),
        }
    return result


def outlier_report(df, id_column, target_column) -> dict:
    """Report only: nothing is removed."""
    flagged = []
    for column in numeric_features(df, id_column, target_column):
        values = df[column].dropna()
        if values.nunique() <= 2:  # flags like 0/1 have no meaningful outliers
            continue
        box = _box_stats(values)
        if box["iqr"] and box["outlier_count"] > 0:
            flagged.append({
                "column": column,
                "outlier_count": box["outlier_count"],
                "outlier_pct": round(box["outlier_count"] / len(values) * 100, 2),
                "lower_fence": box["lower_fence"],
                "upper_fence": box["upper_fence"],
            })
    return {
        "method": "1.5 x IQR rule",
        "columns": flagged,
        "note": (
            "Outliers are reported, not removed. In customer data an extreme value is often a real, "
            "important customer. Optional clipping is applied later inside the model pipeline, "
            "fitted on training data only."
        ),
    }


def generate_insights(df, id_column, target_column) -> list[str]:
    """Plain-English findings built only from values computed on this dataset."""
    n_features = len(feature_columns(df, id_column, target_column))
    insights = [f"The dataset has {len(df)} customers and {n_features} features."]

    y, info = target_binary(df, target_column)
    if y is None:
        insights.append("No target column is selected, so churn analysis is skipped.")
        return insights

    insights.append(
        f"Overall churn rate is {y.mean() * 100:.1f}% "
        f"({int(y.sum())} of {int(y.notna().sum())} labelled customers; "
        f"'{info['positive_class']}' counted as churn, {info['decided_by']})."
    )

    candidates = []
    for column in categorical_features(df, id_column, target_column):
        rows = [r for r in group_table(df[column], y) if r["customers"] >= MIN_GROUP_SIZE]
        if len(rows) >= 2:
            high = max(rows, key=lambda r: r["churn_rate_pct"])
            low = min(rows, key=lambda r: r["churn_rate_pct"])
            candidates.append((high["churn_rate_pct"] - low["churn_rate_pct"], column, high, low))
    for _, column, high, low in sorted(candidates, key=lambda c: c[0], reverse=True)[:5]:
        insights.append(
            f"By {column}, churn is highest for '{high['value']}' ({high['churn_rate_pct']}%, "
            f"{high['customers']} customers) and lowest for '{low['value']}' "
            f"({low['churn_rate_pct']}%, {low['customers']} customers)."
        )

    related = correlation(df, id_column, target_column)["with_target"]
    if related and abs(related[0]["correlation"]) >= 0.1:
        top = related[0]
        direction = "lower" if top["correlation"] < 0 else "higher"
        insights.append(
            f"'{top['feature']}' has the strongest linear relationship with churn "
            f"(correlation {top['correlation']}): higher values go with {direction} churn. "
            "Correlation does not prove cause."
        )

    detected = detect_columns(df)
    if "monthly_charges" in detected:
        charges = df[detected["monthly_charges"]]
        total = charges.sum()
        if total > 0:
            lost = charges[y == 1].sum()
            insights.append(
                f"Customers marked as churned account for {lost / total * 100:.1f}% "
                f"of total monthly charges ({lost:,.2f} of {total:,.2f})."
            )
    return insights