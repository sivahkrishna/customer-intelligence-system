"""Compute real statistics for exploratory data analysis."""

import pandas as pd

TARGET = "Churn"
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]


def overview_metrics(df: pd.DataFrame) -> dict:
    """Headline numbers. Only includes a metric if its column exists."""
    metrics = {
        "total_customers": len(df),
        "total_features": df.shape[1] - (1 if TARGET in df.columns else 0),
    }
    if "tenure" in df.columns:
        metrics["average_tenure_months"] = round(df["tenure"].mean(), 1)
    if "MonthlyCharges" in df.columns:
        metrics["average_monthly_charges"] = round(df["MonthlyCharges"].mean(), 2)
    if "TotalCharges" in df.columns:
        metrics["total_revenue_billed"] = round(df["TotalCharges"].sum(), 2)
    if TARGET in df.columns:
        metrics["churn_rate_pct"] = round(df[TARGET].mean() * 100, 1)
    return metrics


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, median, std, min and max for numeric columns (excluding target)."""
    numeric = df.select_dtypes(include="number").drop(columns=[TARGET], errors="ignore")
    return numeric.agg(["mean", "median", "std", "min", "max"]).T.round(2)


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a 'tenure_group' column."""
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    return df


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churned customers and churn rate for each value of a column."""
    grouped = df.groupby(column, observed=True)[TARGET].agg(
        customers="count", churned="sum"
    )
    grouped["churn_rate_pct"] = (grouped["churned"] / grouped["customers"] * 100).round(1)
    return grouped.sort_values("churn_rate_pct", ascending=False).reset_index()


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation between all numeric columns (including the churn target)."""
    return df.select_dtypes(include="number").corr().round(2)


def revenue_at_risk(df: pd.DataFrame) -> dict:
    """Monthly revenue belonging to customers who churned."""
    total_monthly = df["MonthlyCharges"].sum()
    lost_monthly = df.loc[df[TARGET] == 1, "MonthlyCharges"].sum()
    return {
        "total_monthly_revenue": round(total_monthly, 2),
        "monthly_revenue_from_churned": round(lost_monthly, 2),
        "share_of_monthly_revenue_pct": round(lost_monthly / total_monthly * 100, 1),
    }


def generate_insights(df: pd.DataFrame) -> list[str]:
    """Write plain-English findings using only values computed from the data."""
    insights = []
    overall = df[TARGET].mean() * 100
    insights.append(
        f"Overall churn rate is {overall:.1f}% "
        f"({int(df[TARGET].sum())} of {len(df)} customers)."
    )

    data = add_tenure_group(df)
    for column, label in [
        ("Contract", "contract type"),
        ("InternetService", "internet service"),
        ("PaymentMethod", "payment method"),
        ("tenure_group", "tenure group"),
    ]:
        if column not in data.columns:
            continue
        table = churn_rate_by(data, column)
        top, bottom = table.iloc[0], table.iloc[-1]
        insights.append(
            f"By {label}, churn is highest for '{top[column]}' "
            f"({top['churn_rate_pct']}%, {top['customers']} customers) and lowest for "
            f"'{bottom[column]}' ({bottom['churn_rate_pct']}%, {bottom['customers']} customers)."
        )

    risk = revenue_at_risk(df)
    insights.append(
        f"Churned customers account for {risk['share_of_monthly_revenue_pct']}% "
        f"of monthly recurring charges (${risk['monthly_revenue_from_churned']:,.2f} "
        f"of ${risk['total_monthly_revenue']:,.2f})."
    )
    return insights