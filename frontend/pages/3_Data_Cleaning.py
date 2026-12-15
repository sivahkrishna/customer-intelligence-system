"""Page: data cleaning (review problems, preview changes, apply cleaning, read the report)."""

import pandas as pd
import streamlit as st

from frontend.components import charts
from frontend.components.metric_cards import metric_row
from frontend.services import session
from frontend.services.api_client import ApiError, AuthExpired

client = session.get_client()


def suggest_irrelevant_columns(profile: dict, protected: list[str]) -> dict[str, str]:
    """Columns worth a second look. Suggestions only: the user decides."""
    suggestions = {}
    for column in profile["columns"]:
        name = column["name"]
        if name in protected:
            continue
        if column["unique_count"] <= 1:
            suggestions[name] = "constant: carries no information"
        elif column["unique_count"] == profile["row_count"] and column["kind"] == "categorical":
            suggestions[name] = "unique for every row: looks like an identifier"
    return suggestions


def fetch_saved_report(dataset_id: int) -> dict | None:
    """The saved cleaning report, or None if the dataset has not been cleaned yet."""
    try:
        return client.get_cleaning_report(dataset_id)
    except AuthExpired:
        session.expire_session()
    except ApiError as error:
        if error.status_code != 404:
            st.error(error.message)
    return None


def render_report(report: dict) -> None:
    metric_row([
        ("Original rows", f"{report['original_rows']:,}", None),
        ("Final rows", f"{report['final_rows']:,}", None),
        ("Duplicates removed", report["duplicates_removed"], None),
        ("Blank cells → missing", report["blank_text_cells_set_to_missing"],
         "Whitespace-only text turned into real missing values"),
        ("Columns converted", len(report["columns_converted_to_numeric"]),
         "Text columns that really hold numbers"),
        ("Columns dropped", len(report["columns_dropped"]), None),
    ])

    st.markdown("**What was done**")
    for operation in report["operations"]:
        st.write(f"- {operation}")

    if report["missing_values_remaining"]:
        st.markdown("**Missing values still in the data**")
        st.caption("They are filled later inside the model pipeline, using statistics from the "
                   "training data only. Filling them here, using the whole dataset, would leak "
                   "information from the test set.")
        st.dataframe(pd.DataFrame({
            "Column": list(report["missing_values_remaining"]),
            "Missing cells": list(report["missing_values_remaining"].values()),
        }))

    outliers = report["outliers"]
    st.markdown("**Outliers (reported, never removed)**")
    if outliers["columns"]:
        st.dataframe(pd.DataFrame(outliers["columns"]))
    else:
        st.write("No numeric column has values outside the 1.5 × IQR fences.")
    st.caption(outliers["note"])

    with st.expander("What the model pipeline will do next"):
        for item in report["left_for_model_pipeline"]:
            st.write(f"- {item}")
    for warning in report["warnings"]:
        st.warning(warning)


# ------------------------------------------------------------------ page
st.title("🧹 Data Cleaning")
session.show_flash()
dataset = session.require_active_dataset()
profile = session.get_profile(dataset["id"])
if profile is None:
    st.stop()
st.subheader(f"Dataset: {dataset['dataset_name']}")

# ---- 1. what is wrong with the raw data?
st.markdown("### 1 · What is wrong with the raw data?")
columns = profile["columns"]
metric_row([
    ("Duplicate rows", profile["duplicate_rows"], "Fully identical rows"),
    ("Columns with missing values", sum(1 for c in columns if c["missing_count"]), None),
    ("Blank text cells", sum(c["blank_text_count"] for c in columns),
     "Cells containing only spaces. They look empty but are not 'missing' yet."),
    ("Numbers stored as text", sum(1 for c in columns if c["looks_numeric_but_is_text"]),
     "Text columns where almost every value is a number"),
])
missing_fig = charts.missing_values_chart(columns)
if missing_fig is None:
    st.success("No missing or blank cells found.")
else:
    charts.show_chart(missing_fig, "missing_chart")
for warning in profile["warnings"]:
    st.write(f"- {warning}")

# ---- 2. options
st.markdown("### 2 · Choose cleaning options")
protected = [c for c in (dataset["id_column"], dataset["target_column"]) if c]
droppable = [c["name"] for c in columns if c["name"] not in protected]
suggestions = suggest_irrelevant_columns(profile, protected)
if suggestions:
    st.caption("Worth reviewing: " + "; ".join(f"**{name}** ({why})" for name, why in suggestions.items()))
else:
    st.caption("No obviously irrelevant columns detected.")

with st.form("cleaning_form"):
    remove_duplicates = st.checkbox("Remove duplicate rows", value=True)
    convert_numeric = st.checkbox(
        "Convert text columns that contain numbers into numeric columns", value=True,
        help="Blank values in those columns become real missing values.",
    )
    drop = st.multiselect(
        "Columns to drop (optional)", droppable,
        help="The customer ID and target columns are protected and cannot be dropped.",
    )
    left, right = st.columns(2)
    preview_clicked = left.form_submit_button("Preview changes (saves nothing)")
    apply_clicked = right.form_submit_button("Apply cleaning", type="primary")

if preview_clicked or apply_clicked:
    with st.spinner("Cleaning..."):
        report = session.safe_call(
            client.clean_dataset, dataset["id"], remove_duplicates, convert_numeric, drop,
            dry_run=preview_clicked,
        )
    if report is not None:
        if preview_clicked:
            st.session_state["cleaning_previews"][dataset["id"]] = report
        else:
            session.clear_dataset_cache(dataset["id"])  # analytics must be recomputed
            session.flash("Cleaning applied. Analytics now use the cleaned data.")
            st.rerun()

# ---- 3. report
st.markdown("### 3 · Cleaning report")
preview = st.session_state["cleaning_previews"].get(dataset["id"])
if preview is not None:
    st.warning("**Preview only.** Nothing has been saved. Press **Apply cleaning** to keep these changes.")
    render_report(preview)
else:
    saved = fetch_saved_report(dataset["id"])
    if saved is None:
        st.info("This dataset has not been cleaned yet. Preview the changes above, then apply them.")
    else:
        st.success("This report describes the cleaned data currently in use.")
        render_report(saved)