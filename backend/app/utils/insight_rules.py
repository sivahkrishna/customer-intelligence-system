"""Deterministic insight text built from verified facts. No AI and no I/O.
Every sentence lists the ids of the facts it uses, so it can be traced."""

SECTIONS = {
    "summary": "Overall customer behaviour",
    "churn_patterns": "Churn patterns",
    "high_value_segments": "High-value segments",
    "retention_opportunities": "Retention opportunities",
    "revenue": "Revenue observations",
    "model_and_risk": "Model and risk scores",
}

# Business rules (not statistical standards). Change them to suit the business.
ELEVATED_CHURN_MULTIPLIER = 1.2   # "elevated" = at least 1.2x the overall churn rate
HIGH_REVENUE_SHARE_PCT = 20       # a segment holding this share of revenue counts as significant
MIN_DRIVER_CUSTOMERS = 100        # ignore small groups when suggesting action
LOW_RECALL_PCT = 60               # below this, warn that the model misses many churners


def _by_type(facts: list[dict], kind: str) -> list[dict]:
    return [fact for fact in facts if fact["type"] == kind]


def _first(facts: list[dict], kind: str) -> dict | None:
    items = _by_type(facts, kind)
    return items[0] if items else None


def build_findings(facts: list[dict]) -> list[dict]:
    """Statistical findings: sentences filled in from computed numbers."""
    out: list[dict] = []

    def add(section: str, text: str, *fact_ids: str) -> None:
        out.append({"section": section, "text": text, "fact_ids": list(fact_ids)})

    dataset, churn, value = _first(facts, "dataset"), _first(facts, "churn"), _first(facts, "customer_value")
    if dataset:
        add("summary", f"The dataset has {dataset['customers']:,} customers described by "
                       f"{dataset['features']} features.", "dataset")
    if churn:
        add("summary", f"The overall churn rate is {churn['churn_rate_pct']}% "
                       f"({churn['churned_customers']:,} of {churn['labelled_customers']:,} labelled customers).",
            "churn")
    if value:
        labels = {"average_tenure": "average tenure", "average_age": "average age",
                  "average_monthly_charges": "average monthly charges",
                  "average_billed_per_customer": "average amount billed per customer"}
        parts = [f"{label} {value[key]:,}" for key, label in labels.items() if key in value]
        if parts:
            add("summary", "Typical customer: " + ", ".join(parts) + ".", "customer_value")

    for driver in _by_type(facts, "churn_driver"):
        high, low = driver["highest"], driver["lowest"]
        add("churn_patterns",
            f"By {driver['column']}, churn is highest for '{high['group']}' ({high['churn_rate_pct']}%, "
            f"{high['customers']:,} customers) and lowest for '{low['group']}' ({low['churn_rate_pct']}%, "
            f"{low['customers']:,} customers).", driver["id"])
    numeric = _first(facts, "numeric_driver")
    if numeric:
        direction = "lower" if numeric["correlation"] < 0 else "higher"
        add("churn_patterns",
            f"'{numeric['feature']}' has the strongest linear relationship with churn "
            f"(correlation {numeric['correlation']}): higher values go with {direction} churn. "
            "Correlation does not prove cause.", "numeric_driver")
    tenure = _first(facts, "tenure_pattern")
    if tenure:
        high, low = tenure["highest"], tenure["lowest"]
        add("churn_patterns",
            f"Churn is highest in the tenure group '{high['group']}' ({high['churn_rate_pct']}%, "
            f"{high['customers']:,} customers) and lowest in '{low['group']}' ({low['churn_rate_pct']}%, "
            f"{low['customers']:,} customers).", "tenure_pattern")

    segments = _by_type(facts, "segment")
    if segments:
        ranked = sorted(segments, key=lambda s: s.get("share_of_monthly_revenue_pct", s["share_of_customers_pct"]),
                        reverse=True)
        for seg in ranked[:3]:
            text = (f"Segment '{seg['name']}': {seg['customers']:,} customers "
                    f"({seg['share_of_customers_pct']}% of all customers")
            if "share_of_monthly_revenue_pct" in seg:
                text += f", {seg['share_of_monthly_revenue_pct']}% of monthly revenue"
            text += ")"
            if "churn_rate_pct" in seg:
                text += f", churn rate {seg['churn_rate_pct']}%"
            add("high_value_segments", text + ".", seg["id"])
        with_churn = [s for s in segments if "churn_rate_pct" in s]
        if with_churn:
            worst = max(with_churn, key=lambda s: s["churn_rate_pct"])
            add("retention_opportunities",
                f"The highest churn is in segment '{worst['name']}' ({worst['churn_rate_pct']}%, "
                f"{worst['customers']:,} customers).", worst["id"])

    revenue = _first(facts, "revenue_at_risk")
    if revenue:
        add("revenue", f"Customers marked as churned account for {revenue['share_of_monthly_charges_pct']}% "
                       "of total monthly charges.", "revenue_at_risk")

    risk, model = _first(facts, "risk"), _first(facts, "model")
    if risk:
        add("model_and_risk", f"{risk['customers_scored']:,} customers have saved risk scores: "
                              f"{risk['high_risk']:,} High, {risk['medium_risk']:,} Medium and "
                              f"{risk['low_risk']:,} Low risk.", "risk")
    if model:
        add("model_and_risk", f"The latest model ({model['model_name']}) reaches ROC-AUC {model['roc_auc']} "
                              f"on held-out data, catching {model['recall_pct']}% of churners with "
                              f"{model['precision_pct']}% precision.", "model")
    return out


def build_suggestions(facts: list[dict]) -> list[dict]:
    """Rule-based suggestions: fixed rules applied to the facts. Ideas to investigate, not predictions."""
    out: list[dict] = []

    def add(section: str, text: str, rule: str, *fact_ids: str) -> None:
        out.append({"section": section, "text": text, "fact_ids": list(fact_ids), "rule": rule})

    churn = _first(facts, "churn")
    overall = churn["churn_rate_pct"] if churn else None
    segments = [s for s in _by_type(facts, "segment") if "churn_rate_pct" in s]

    if overall is not None and segments:
        worst = max(segments, key=lambda s: s["churn_rate_pct"])
        share = worst.get("share_of_monthly_revenue_pct")
        if (worst["churn_rate_pct"] >= overall * ELEVATED_CHURN_MULTIPLIER
                and share is not None and share >= HIGH_REVENUE_SHARE_PCT):
            add("retention_opportunities",
                f"Consider prioritising retention outreach for segment '{worst['name']}': it combines a "
                f"{worst['churn_rate_pct']}% churn rate with {share}% of monthly revenue.",
                "high_churn_high_revenue_segment", worst["id"], "churn")

        with_revenue = [s for s in segments if "share_of_monthly_revenue_pct" in s]
        if with_revenue:
            top = max(with_revenue, key=lambda s: s["share_of_monthly_revenue_pct"])
            if top["churn_rate_pct"] <= overall and top["id"] != (worst["id"] if share else None):
                add("high_value_segments",
                    f"Consider protecting segment '{top['name']}': it contributes "
                    f"{top['share_of_monthly_revenue_pct']}% of monthly revenue and churns less than average "
                    f"({top['churn_rate_pct']}% against {overall}% overall).",
                    "protect_valuable_stable_segment", top["id"], "churn")

    if overall is not None:
        for driver in _by_type(facts, "churn_driver"):
            high = driver["highest"]
            if high["churn_rate_pct"] >= overall * ELEVATED_CHURN_MULTIPLIER and high["customers"] >= MIN_DRIVER_CUSTOMERS:
                add("churn_patterns",
                    f"Consider investigating why customers with {driver['column']} = '{high['group']}' churn at "
                    f"{high['churn_rate_pct']}% compared with {overall}% overall. A targeted offer or outreach "
                    "for this group may be worth testing.", "elevated_churn_group", driver["id"], "churn")

        tenure = _first(facts, "tenure_pattern")
        if (tenure and tenure["highest_is_shortest_tenure"]
                and tenure["highest"]["churn_rate_pct"] >= overall * ELEVATED_CHURN_MULTIPLIER):
            add("retention_opportunities",
                f"Customers in the shortest tenure group '{tenure['highest']['group']}' churn at "
                f"{tenure['highest']['churn_rate_pct']}%. Consider reviewing onboarding and early-lifecycle "
                "engagement.", "early_tenure_churn", "tenure_pattern", "churn")

    risk = _first(facts, "risk")
    if risk and risk["high_risk"] > 0:
        add("retention_opportunities",
            f"Consider reviewing the {risk['high_risk']:,} customers currently marked High Risk first "
            "(they are listed on the Churn Prediction page).", "review_high_risk", "risk")

    model = _first(facts, "model")
    if model and model["recall_pct"] < LOW_RECALL_PCT:
        add("model_and_risk",
            f"The latest model catches only {model['recall_pct']}% of churners. Consider lowering the risk "
            "thresholds or retraining before acting on its scores.", "low_recall_model", "model")
    return out


def build_narrative(facts: list[dict]) -> str:
    dataset, churn = _first(facts, "dataset"), _first(facts, "churn")
    parts = []
    if dataset and churn:
        parts.append(f"Across {dataset['customers']:,} customers, {churn['churn_rate_pct']}% have churned.")
    drivers = _by_type(facts, "churn_driver")
    if drivers:
        names = ", ".join(f"'{d['column']}'" for d in drivers[:3])
        parts.append(f"Churn differs most between groups defined by {names}.")
    segments = [s for s in _by_type(facts, "segment") if "churn_rate_pct" in s]
    if segments:
        worst = max(segments, key=lambda s: s["churn_rate_pct"])
        parts.append(f"The segment with the highest churn is '{worst['name']}' ({worst['churn_rate_pct']}%).")
    risk = _first(facts, "risk")
    if risk:
        parts.append(f"{risk['high_risk']:,} of {risk['customers_scored']:,} scored customers are currently High Risk.")
    if not parts:
        parts.append("There is not yet enough information to summarise. Select a target column, train a model "
                     "and run segmentation to unlock richer insights.")
    return " ".join(parts)