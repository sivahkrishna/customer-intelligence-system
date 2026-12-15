"""Page: churn prediction (train and compare, evaluate, predict one customer, score many)."""

import io

import pandas as pd
import streamlit as st

from frontend.components import charts
from frontend.components.metric_cards import metric_row
from frontend.services import session

client = session.get_client()
ALL_MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]


def coerce(value: str):
    """Category values arrive as text; numeric flags (like 0/1) must go back as numbers."""
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def render_evaluation(metrics: dict) -> None:
    test = metrics["test_metrics"]
    positive, negative = metrics["positive_class"], metrics["negative_class"]

    st.markdown(f"#### Selected model: {metrics['model_name']}")
    for warning in metrics["warnings"]:
        st.warning(warning)

    metric_row([
        ("ROC-AUC", f"{test['roc_auc']:.3f}", "How well customers are ranked by risk. 0.5 = coin flip, 1.0 = perfect."),
        ("Recall", f"{test['recall']:.1%}", "Of the customers who really churned, the share we caught."),
        ("Precision", f"{test['precision']:.1%}", "Of the customers we flagged, the share who really churn."),
        ("F1", f"{test['f1']:.3f}", "A single score balancing precision and recall."),
        ("Accuracy", f"{test['accuracy']:.1%}", "Share of all predictions that were right. Misleading when classes are imbalanced."),
    ])
    rate = metrics["positive_rate_pct"]
    majority_label, baseline = (negative, 100 - rate) if rate < 50 else (positive, rate)
    st.caption(f"Context: {rate:.1f}% of customers are '{positive}'. A model that always answered "
               f"'{majority_label}' would be {baseline:.1f}% accurate while catching nobody. "
               "That is why accuracy alone is not used to pick or judge a model.")

    st.markdown("##### Model comparison")
    st.caption(f"Selection rule: {metrics['selection_rule']}. The test set is only used to report results.")
    comparison = pd.DataFrame(metrics["model_comparison"]).set_index("model")
    st.dataframe(comparison)
    charts.show_chart(charts.model_comparison_chart(metrics["model_comparison"], metrics["model_name"]),
                      f"comparison_{metrics['model_id']}")

    left, right = st.columns(2)
    with left:
        charts.show_chart(
            charts.confusion_matrix_chart(metrics["confusion_matrix"], negative, positive),
            f"confusion_{metrics['model_id']}")
    with right:
        charts.show_chart(
            charts.roc_chart(metrics["roc_curve"]["fpr"], metrics["roc_curve"]["tpr"], test["roc_auc"]),
            f"roc_{metrics['model_id']}")

    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    st.markdown("**In plain language (test set)**")
    if tp + fn:
        st.write(f"- Of **{tp + fn:,}** customers who really churned ('{positive}'), the model caught "
                 f"**{tp:,}** ({tp / (tp + fn):.0%}). That is the **recall**.")
    if tp + fp:
        st.write(f"- Of **{tp + fp:,}** customers it flagged, **{tp:,}** really churned "
                 f"({tp / (tp + fp):.0%}). That is the **precision**.")
    st.write(f"- It missed **{fn:,}** churners (they leave unnoticed) and wrongly flagged "
             f"**{fp:,}** loyal customers (a retention offer wasted on them).")

    with st.expander("Why recall, precision, F1 and ROC-AUC matter for churn"):
        st.write("- **Recall** is the cost of silent losses: each missed churner is revenue you did not try to save.")
        st.write("- **Precision** is the cost of wasted effort: each wrongly flagged customer gets an offer they did not need.")
        st.write("- **F1** balances the two when you can't decide which hurts more.")
        st.write("- **ROC-AUC** judges the *ranking* of customers by risk regardless of any cut-off, "
                 "so it compares models fairly before you pick thresholds.")
        st.write("- Moving the decision threshold trades recall for precision. The risk bands in "
                 "Settings are your business-rule version of that trade-off.")

    with st.expander("Features and training details"):
        st.write(f"- Numeric features: {', '.join(metrics['numeric_features']) or 'none'}")
        st.write(f"- Text features: {', '.join(metrics['categorical_features']) or 'none'}")
        if metrics["excluded_features"]:
            st.write("- Left out of training: " + "; ".join(
                f"{name} ({why})" for name, why in metrics["excluded_features"].items()))
        st.write(f"- Rows: {metrics['train_rows']:,} training, {metrics['test_rows']:,} test "
                 f"({metrics['rows_without_target']} rows without a target value were excluded)")
        st.write(f"- Cross-validation folds: {metrics['cv_folds']}; outlier clipping: "
                 f"{'on' if metrics['clip_outliers'] else 'off'}")
        st.write(f"- 'Churn' means '{positive}' in column '{metrics['target_column']}'")


def customer_form(metrics: dict, summary: dict):
    """Build an input form from the model's own feature list. Returns (submitted, customer)."""
    numeric_stats, categories = summary["numeric"], summary["categorical"]
    numeric_features = metrics["numeric_features"]
    customer = {}
    with st.form("predict_form"):
        columns = st.columns(3)
        for position, feature in enumerate(numeric_features + metrics["categorical_features"]):
            slot = columns[position % 3]
            key = f"pf_{metrics['model_id']}_{feature}"
            groups = categories.get(feature)
            if groups:  # a dropdown of real values: typos are impossible
                options = [coerce(g["value"]) if feature in numeric_features else g["value"] for g in groups]
                customer[feature] = slot.selectbox(feature, options, key=key)
            elif feature in numeric_features:
                stats = numeric_stats.get(feature, {})
                low, high = stats.get("min"), stats.get("max")
                whole = low is not None and high is not None and float(low).is_integer() and float(high).is_integer()
                customer[feature] = slot.number_input(
                    feature, value=float(stats.get("median") or 0.0), step=1.0 if whole else 0.1, key=key)
            else:
                customer[feature] = slot.text_input(feature, key=key)
        submitted = st.form_submit_button("Predict churn", type="primary")
    return submitted, customer


def render_prediction(result: dict, metrics: dict) -> None:
    probability, category = result["churn_probability"], result["risk_category"]
    left, right = st.columns([1, 1])
    with left:
        charts.show_chart(
            charts.risk_gauge(probability, result["thresholds"]["low"], result["thresholds"]["high"]), "gauge")
    with right:
        message = f"**{category}** · churn probability {probability:.1%}"
        {"Low Risk": st.success, "Medium Risk": st.warning, "High Risk": st.error}[category](message)
        outcome = metrics["positive_class"] if result["predicted_class"] == 1 else metrics["negative_class"]
        st.write(f"Model's yes/no call at the fixed 0.50 decision threshold: **{outcome}**")
        st.caption("The risk category uses the thresholds from Settings (a business rule). "
                   "The probability itself never changes with them.")

    factors = result.get("top_factors") or []
    if factors:
        charts.show_chart(charts.factors_chart(factors), "factors")
        for factor in factors:
            st.write(f"- **{factor['feature']}** = {factor['customer_value']} "
                     f"(typical: {factor['typical_value']}): {factor['direction']}, "
                     f"{factor['effect_pct_points']:+.1f} points")
        st.caption("Each factor compares this customer's value with a typical one (median or most common "
                   "in the training data), changing one feature at a time. It shows what is unusual about "
                   "this customer, not proof of cause.")
    else:
        st.info("No single feature moves this customer's risk by more than 1 percentage point.")


# ------------------------------------------------------------------ page
st.title("🎯 Churn Prediction")
session.show_flash()
dataset = session.require_active_dataset()
if not dataset["target_column"]:
    st.info("Choose a churn target column for this dataset first.")
    st.page_link("pages/2_Datasets.py", label="Choose a target column", icon="📁")
    st.stop()
st.subheader(f"Dataset: {dataset['dataset_name']}")

models_page = session.get_cached("models", dataset["id"], lambda ds: client.list_models(ds, 1, 50),
                                 spinner="Loading models...")
if models_page is None:
    st.stop()
models = models_page["items"]

selected_id, metrics = None, None
if models:
    labels = {m["id"]: f"#{m['id']} · {m['model_name']} · ROC-AUC {(m['roc_auc'] or 0):.3f} · "
                       f"{m['created_at'][:16].replace('T', ' ')}" for m in models}
    ids = list(labels)
    remembered = st.session_state.setdefault("selected_model", {}).get(dataset["id"])
    selected_id = st.selectbox("Model to use", ids, index=ids.index(remembered) if remembered in ids else 0,
                               format_func=labels.get)
    st.session_state["selected_model"][dataset["id"]] = selected_id
    metrics = session.get_cached(f"metrics:{selected_id}", dataset["id"],
                                 lambda _dataset_id: client.get_model_metrics(selected_id),
                                 spinner="Loading model details...")

tab_train, tab_one, tab_many = st.tabs(["Train & evaluate", "Predict one customer", "Predict many customers"])

# ------------------------------------------------------------------ train and evaluate
with tab_train:
    st.write("Training compares up to four algorithms with cross-validation, picks the best by "
             "cross-validated ROC-AUC, and reports its score on a held-out test set. It can take a "
             "minute or two; keep this page open.")
    with st.form("train_form"):
        chosen = st.multiselect("Models to compare", ALL_MODELS, default=ALL_MODELS)
        left, right = st.columns(2)
        cv_folds = left.slider("Cross-validation folds", 3, 10, 5)
        test_size = right.slider("Share of data held out for testing", 0.10, 0.40, 0.20, 0.05)
        clip = st.checkbox("Clip outliers (IQR rule, learned from training data only)", value=False)
        trained = st.form_submit_button("Train and compare models", type="primary")
    if trained:
        if not chosen:
            st.error("Choose at least one model.")
        else:
            with st.spinner("Training... this can take a minute or two. Please keep this page open."):
                result = session.safe_call(client.train_models, dataset["id"], chosen, cv_folds, test_size, clip)
            if result:
                session.clear_dataset_cache(dataset["id"])
                st.session_state["selected_model"][dataset["id"]] = result["trained_model"]["id"]
                session.clear_cached("pred_summary", dataset["id"])   # the dashboard must re-read saved predictions
                session.flash(f"Trained model #{result['trained_model']['id']}: "
                              f"{result['trained_model']['model_name']} was selected as the best.")
                st.rerun()
    if metrics is None:
        st.info("No model has been trained for this dataset yet.")
    else:
        render_evaluation(metrics)

# ------------------------------------------------------------------ predict one
with tab_one:
    if metrics is None:
        st.info("Train a model first.")
    else:
        summary = session.get_cached("summary", dataset["id"], client.get_summary,
                                     spinner="Loading category values...")
        if summary is None:
            st.stop()
        low, high = session.get_risk_thresholds()
        st.caption(f"Risk bands: Low < {low:.2f} ≤ Medium < {high:.2f} ≤ High (change them in Settings).")
        submitted, customer = customer_form(metrics, summary)
        if submitted:
            with st.spinner("Scoring..."):
                result = session.safe_call(client.predict, metrics["model_id"], customer, low, high, True)
            if result:
                st.session_state["last_prediction"] = {"model_id": metrics["model_id"], "result": result}
        stored = st.session_state.get("last_prediction")
        if stored and stored["model_id"] == metrics["model_id"]:
            render_prediction(stored["result"], metrics)

# ------------------------------------------------------------------ predict many
with tab_many:
    if metrics is None:
        st.info("Train a model first.")
    else:
        summary = session.get_cached("summary", dataset["id"], client.get_summary,
                                     spinner="Loading category values...")
        if summary is None:
            st.stop()
        low, high = session.get_risk_thresholds()
        st.caption(f"Risk bands: Low < {low:.2f} ≤ Medium < {high:.2f} ≤ High (change them in Settings).")

        features = metrics["numeric_features"] + metrics["categorical_features"]
        example = {}
        if dataset["id_column"]:
            example[dataset["id_column"]] = "customer-001"
        for feature in features:
            groups = summary["categorical"].get(feature)
            example[feature] = groups[0]["value"] if groups else summary["numeric"].get(feature, {}).get("median", 0)
        st.download_button("⬇️ Download a CSV template", pd.DataFrame([example]).to_csv(index=False),
                           file_name="customers_template.csv", mime="text/csv",
                           help="One example row with the columns the model needs.")

        uploaded = st.file_uploader("CSV of customers to score", type=["csv"], key=f"bulk_{metrics['model_id']}")
        save = st.checkbox("Save these predictions to the database", value=True,
                           help="Saved predictions can feed dashboard summaries later.")
        if uploaded is not None and st.button("Score customers", type="primary"):
            with st.spinner("Scoring customers..."):
                outcome = session.safe_call(client.bulk_predict, metrics["model_id"], uploaded.name,
                                            uploaded.getvalue(), low, high, save)
            if outcome:
                csv_bytes, saved_rows = outcome
                st.session_state["bulk_result"] = {"model_id": metrics["model_id"],
                                                   "csv": csv_bytes, "saved": saved_rows}

        bulk = st.session_state.get("bulk_result")
        if bulk and bulk["model_id"] == metrics["model_id"]:
            report = pd.read_csv(io.BytesIO(bulk["csv"]))
            counts = report["risk_category"].value_counts().to_dict()
            metric_row([
                ("Customers scored", f"{len(report):,}", None),
                ("Average churn probability", f"{report['churn_probability'].mean():.1%}", None),
                ("High risk", counts.get("High Risk", 0), None),
                ("Saved to database", bulk["saved"], "0 when 'save' was switched off"),
            ])
            charts.show_chart(charts.risk_distribution_bar(counts), "risk_distribution")
            st.markdown("**Highest-risk customers**")
            st.dataframe(report.sort_values("churn_probability", ascending=False).head(20))
            st.download_button("⬇️ Download the full report (CSV)", bulk["csv"],
                               file_name=f"churn_predictions_model_{metrics['model_id']}.csv", mime="text/csv")