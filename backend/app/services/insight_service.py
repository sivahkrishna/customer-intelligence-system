"""Business logic for insights. Knows nothing about HTTP.
Order of trust: verified facts -> fixed templates and rules -> (optional) AI, checked by a guard."""

import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.core.exceptions import NotFoundError, TooManyRequestsError
from backend.app.models import Dataset, MLModel
from backend.app.schemas.insights import InsightRequest
from backend.app.services import analytics_service, prediction_service, segmentation_service
from backend.app.utils import analysis, file_handler, insight_guard, insight_rules, llm

INSIGHTS_SUFFIX = ".insights.json"
AI_COOLDOWN_SECONDS = 30
DISCLAIMER = ("Findings are statistics computed from your data. Suggestions are ideas to investigate, not "
              "predictions or guaranteed outcomes. Correlation does not prove cause.")


def provider_status() -> dict:
    provider = llm.get_provider()
    return {
        "provider": settings.llm_provider,
        "configured": provider is not None,
        "model": getattr(provider, "model", None),
    }


def collect_facts(db: Session, dataset: Dataset) -> tuple[list[dict], str, list[str]]:
    """Gather verified, AGGREGATED facts. Never raw rows and never customer IDs."""
    clean = insight_guard.sanitize_text
    df, source = analytics_service.load_analysis_frame(dataset)
    id_col, target = dataset.id_column, dataset.target_column
    missing: list[str] = []

    try:
        y, _ = analysis.target_binary(df, target)
    except ValueError:
        y, target = None, None
    if y is None:
        missing.append("No usable target column is selected, so churn insights are unavailable.")

    overview = analysis.overview(df, id_col, target)
    metrics, detected = overview["metrics"], overview["detected_columns"]

    facts: list[dict] = [{
        "id": "dataset", "type": "dataset",
        "customers": metrics["total_customers"], "features": metrics["total_features"],
    }]

    value = {k: metrics[k] for k in ("average_tenure", "average_age", "average_monthly_charges", "total_revenue")
             if metrics.get(k) is not None}
    if value.get("total_revenue") and metrics["total_customers"]:
        value["average_billed_per_customer"] = round(value["total_revenue"] / metrics["total_customers"], 2)
    if value:
        facts.append({"id": "customer_value", "type": "customer_value", **value})

    if y is not None:
        facts.append({"id": "churn", "type": "churn", "churn_rate_pct": metrics["churn_rate_pct"],
                      "churned_customers": metrics["churned_customers"], "labelled_customers": int(y.notna().sum())})

        candidates = []
        for column in analysis.categorical_features(df, id_col, target):
            rows = [r for r in analysis.group_table(df[column], y) if r["customers"] >= analysis.MIN_GROUP_SIZE]
            if len(rows) >= 2:
                high = max(rows, key=lambda r: r["churn_rate_pct"])
                low = min(rows, key=lambda r: r["churn_rate_pct"])
                candidates.append((high["churn_rate_pct"] - low["churn_rate_pct"], column, high, low))
        candidates.sort(key=lambda c: c[0], reverse=True)
        for number, (gap, column, high, low) in enumerate(candidates[:3], start=1):
            facts.append({
                "id": f"driver_{number}", "type": "churn_driver", "column": clean(column),
                "highest": {"group": clean(high["value"]), "customers": high["customers"],
                            "churn_rate_pct": high["churn_rate_pct"]},
                "lowest": {"group": clean(low["value"]), "customers": low["customers"],
                           "churn_rate_pct": low["churn_rate_pct"]},
                "gap_pct": round(gap, 1),
            })

        related = analysis.correlation(df, id_col, target)["with_target"]
        if related and abs(related[0]["correlation"]) >= 0.1:
            facts.append({"id": "numeric_driver", "type": "numeric_driver",
                          "feature": clean(related[0]["feature"]), "correlation": related[0]["correlation"]})

        groups = analysis.business_analysis(df, id_col, target).get("tenure_groups")
        if groups and len(groups) >= 2 and "churn_rate_pct" in groups[0]:
            high = max(groups, key=lambda g: g["churn_rate_pct"])
            low = min(groups, key=lambda g: g["churn_rate_pct"])
            facts.append({
                "id": "tenure_pattern", "type": "tenure_pattern",
                "highest": {"group": clean(high["value"]), "customers": high["customers"],
                            "churn_rate_pct": high["churn_rate_pct"]},
                "lowest": {"group": clean(low["value"]), "customers": low["customers"],
                           "churn_rate_pct": low["churn_rate_pct"]},
                "highest_is_shortest_tenure": groups.index(high) == 0,
            })

        if "monthly_charges" in detected:
            charges = df[detected["monthly_charges"]]
            if charges.sum() > 0:
                facts.append({"id": "revenue_at_risk", "type": "revenue_at_risk",
                              "share_of_monthly_charges_pct": round(float(charges[y == 1].sum() / charges.sum() * 100), 1)})

    try:
        summary = segmentation_service.get_summary(dataset)
        facts.append({"id": "segmentation", "type": "segmentation", "segments": summary["n_clusters"],
                      "silhouette": summary["silhouette_score"]})
        for record in summary["segments"]:
            fact = {"id": f"segment_{record['cluster_id']}", "type": "segment", "name": clean(record["segment_name"]),
                    "customers": record["customers"], "share_of_customers_pct": record["share_of_customers_pct"]}
            for key in ("share_of_monthly_revenue_pct", "churn_rate_pct"):
                if key in record:
                    fact[key] = record[key]
            fact["averages"] = {clean(k[4:]): v for k, v in record.items() if k.startswith("avg_")}
            facts.append(fact)
    except NotFoundError:
        missing.append("No segmentation has been run yet.")

    model = db.scalar(select(MLModel).where(MLModel.dataset_id == dataset.id)
                      .order_by(MLModel.created_at.desc(), MLModel.id.desc()).limit(1))
    if model and model.roc_auc is not None:
        facts.append({
            "id": "model", "type": "model", "model_name": clean(model.model_name),
            "roc_auc": round(model.roc_auc, 3), "recall_pct": round((model.recall or 0) * 100, 1),
            "precision_pct": round((model.precision or 0) * 100, 1), "accuracy_pct": round((model.accuracy or 0) * 100, 1),
        })
    else:
        missing.append("No churn model has been trained yet.")

    try:
        saved = prediction_service.summarize_predictions(db, dataset, None, 1)
        scored = saved["customers_scored"]
        counts = saved["risk_counts"]
        facts.append({
            "id": "risk", "type": "risk", "customers_scored": scored,
            "high_risk": counts["High Risk"], "medium_risk": counts["Medium Risk"], "low_risk": counts["Low Risk"],
            "high_risk_pct": round(counts["High Risk"] / scored * 100, 1),
        })
    except NotFoundError:
        missing.append("No predictions have been saved yet.")

    return facts, source, missing


def _check_cooldown(dataset: Dataset) -> None:
    path = file_handler.derived_path(dataset.file_path, INSIGHTS_SUFFIX)
    if not path.exists():
        return
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(previous["generated_at"])).total_seconds()
    except (ValueError, KeyError):
        return
    if previous.get("ai_requested") and age < AI_COOLDOWN_SECONDS:
        raise TooManyRequestsError(
            f"Please wait {int(AI_COOLDOWN_SECONDS - age) + 1} seconds before requesting AI insights again."
        )


def generate_insights(db: Session, dataset: Dataset, request: InsightRequest) -> dict:
    if request.use_ai:
        _check_cooldown(dataset)

    facts, source, missing = collect_facts(db, dataset)
    result = {
        "dataset_id": dataset.id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": source,
        "ai_requested": request.use_ai,
        "generator": "template", "provider": None, "model": None, "fallback_reason": None,
        "narrative": {"text": insight_rules.build_narrative(facts), "source": "template"},
        "findings": insight_rules.build_findings(facts),
        "suggestions": [{**s, "source": "template"} for s in insight_rules.build_suggestions(facts)],
        "verification": None,
        "missing_inputs": missing,
        "sections": insight_rules.SECTIONS,
        "facts": facts,
        "disclaimer": DISCLAIMER,
    }

    if request.use_ai:
        provider = llm.get_provider()
        if provider is None:
            result["fallback_reason"] = "No AI provider is configured on the server. Used the built-in template generator."
        elif not any(f["type"] == "churn" for f in facts):
            result["fallback_reason"] = "There is too little verified data for an AI summary. Used the built-in template generator."
        else:
            try:
                raw = provider.complete(llm.SYSTEM_PROMPT, llm.build_user_prompt(facts))
                checked = insight_guard.validate_ai_output(raw, facts, insight_rules.SECTIONS)
            except (llm.LLMError, insight_guard.InsightGuardError) as error:
                result["fallback_reason"] = f"{error} Used the built-in template generator."
            else:
                accepted = (1 if checked["narrative"] else 0) + len(checked["suggestions"])
                result["verification"] = {
                    "checked_items": checked["checked_items"], "accepted": accepted,
                    "rejected": checked["rejected"],
                    "policy": "Every number must match a fact (rounding allowed); links and markup are rejected; "
                              "suggestions must cite existing fact ids.",
                }
                if accepted == 0:
                    result["fallback_reason"] = "The AI answer failed verification. Used the built-in template generator."
                else:
                    result.update(generator="ai", provider=provider.name, model=provider.model)
                    if checked["narrative"]:
                        result["narrative"] = {"text": checked["narrative"], "source": "ai"}
                    result["suggestions"] += [{**s, "source": "ai", "rule": None} for s in checked["suggestions"]]

    path = file_handler.derived_path(dataset.file_path, INSIGHTS_SUFFIX)
    file_handler.write_atomic(path, lambda p: p.write_text(json.dumps(result), encoding="utf-8"))
    return result


def get_insights(dataset: Dataset) -> dict:
    path = file_handler.derived_path(dataset.file_path, INSIGHTS_SUFFIX)
    if not path.exists():
        raise NotFoundError("No insights yet. Call POST /api/insights/{id}/generate first.")
    return json.loads(path.read_text(encoding="utf-8"))