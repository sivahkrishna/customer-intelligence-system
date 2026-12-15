"""Page: dataset management (upload, history, details, column choice, delete)."""

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from frontend.components.metric_cards import metric_row
from frontend.services import session

NONE_LABEL = "(none)"
client = session.get_client()

st.title("📁 Datasets")
session.show_flash()

tab_upload, tab_list = st.tabs(["Upload a dataset", "My datasets"])

# ---------------------------------------------------------------- upload
with tab_upload:
    uploader_key = f"uploader_{st.session_state['upload_counter']}"
    uploaded = st.file_uploader(
        "Choose a CSV file", type=["csv"], key=uploader_key,
        help="UTF-8 text, comma-separated, with a header row. The server enforces the size limit.",
    )
    if uploaded is None:
        st.info("Choose a CSV file to begin. Not sure which columns to pick? Leave them blank; "
                "the next screen suggests them.")
    else:
        content = uploaded.getvalue()
        try:
            header = pd.read_csv(io.BytesIO(content), nrows=5, encoding="utf-8-sig")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError):
            header = None

        if header is None or header.shape[1] < 2:
            st.error("This file could not be read as a CSV with at least 2 columns.")
        else:
            st.caption(f"{uploaded.name}: first 5 rows")
            st.dataframe(header)
            column_options = [NONE_LABEL] + [str(c) for c in header.columns]
            with st.form("upload_form"):
                name = st.text_input("Dataset name", value=Path(uploaded.name).stem)
                id_choice = st.selectbox("Customer ID column (optional)", column_options)
                target_choice = st.selectbox("Churn target column (optional)", column_options)
                submitted = st.form_submit_button("Upload and validate")
            if submitted:
                with st.spinner("Uploading and validating..."):
                    created = session.safe_call(
                        client.upload_dataset, uploaded.name, content, name,
                        None if id_choice == NONE_LABEL else id_choice,
                        None if target_choice == NONE_LABEL else target_choice,
                    )
                if created:
                    session.set_active_dataset(created)
                    st.session_state["upload_counter"] += 1  # a new key resets the uploader widget
                    session.flash(f"Uploaded '{created['dataset_name']}' "
                                  f"({created['row_count']:,} rows). Review it below.")
                    st.rerun()

# ---------------------------------------------------------------- history
with tab_list:
    left, right = st.columns(2)
    page_size = left.selectbox("Datasets per page", [10, 20, 50], index=0)
    page = right.number_input("Page", min_value=1, value=1, step=1)

    result = session.safe_call(client.list_datasets, int(page), int(page_size))
    if result is not None:
        items = result["items"]
        if result["total"] == 0:
            st.info("You have no datasets yet. Upload one in the first tab.")
        elif not items:
            st.info("There are no datasets on this page. Try a lower page number.")
        else:
            table = pd.DataFrame(items)
            table["created_at"] = pd.to_datetime(table["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
            st.dataframe(table[["id", "dataset_name", "row_count", "column_count",
                                "upload_status", "target_column", "created_at"]])
            st.caption(f"Page {result['page']}: {result['total']} dataset(s) in total.")

            labels = {d["id"]: f"{d['dataset_name']} (#{d['id']})" for d in items}
            active = st.session_state.get("active_dataset")
            ids = list(labels)
            current = ids.index(active["id"]) if active and active["id"] in ids else None
            choice = st.selectbox(
                "Work with this dataset", ids, index=current,
                format_func=labels.get, placeholder="Choose a dataset",
            )
            if choice is not None and (active is None or active["id"] != choice):
                session.set_active_dataset(next(d for d in items if d["id"] == choice))
                st.rerun()

# ---------------------------------------------------------------- details
st.divider()
dataset = session.fetch_active_dataset()
if dataset is None:
    st.info("Select or upload a dataset to see its details here.")
    st.stop()

profile = session.get_profile(dataset["id"])
if profile is None:
    st.stop()

st.subheader(f"Dataset: {dataset['dataset_name']}")
st.caption(f"Customer ID column: {dataset['id_column'] or 'not set'}  ·  "
           f"Target column: {dataset['target_column'] or 'not set'}")

metric_row([
    ("Rows", f"{profile['row_count']:,}", None),
    ("Columns", profile["column_count"], None),
    ("Duplicate rows", profile["duplicate_rows"], "Fully identical rows"),
    ("Missing cells", f"{profile['total_missing_cells']:,}",
     "Blank text such as ' ' is counted separately in the Columns tab"),
    ("Status", dataset["upload_status"].title(), "uploaded → validated → cleaned → trained"),
])

if profile["warnings"]:
    with st.expander(f"⚠️ {len(profile['warnings'])} data-quality warning(s)", expanded=True):
        for warning in profile["warnings"]:
            st.write(f"- {warning}")
else:
    st.success("No data-quality warnings.")

tab_preview, tab_columns, tab_stats, tab_choose, tab_delete = st.tabs(
    ["Preview", "Columns", "Statistics", "Choose columns", "Delete"]
)

with tab_preview:
    st.caption("First rows of the file")
    st.dataframe(pd.DataFrame(profile["preview"]))

with tab_columns:
    st.dataframe(pd.DataFrame(profile["columns"])[[
        "name", "kind", "dtype", "missing_count", "missing_pct",
        "blank_text_count", "unique_count", "looks_numeric_but_is_text",
    ]])

with tab_stats:
    if profile["numeric_stats"]:
        st.caption("Numeric columns")
        st.dataframe(pd.DataFrame(profile["numeric_stats"]).T)
    categorical = list(profile["categorical_summary"])
    if categorical:
        picked = st.selectbox("Most common values of a text column", categorical)
        st.dataframe(pd.DataFrame(profile["categorical_summary"][picked]))

with tab_choose:
    column_names = [c["name"] for c in profile["columns"]]
    options = [NONE_LABEL] + column_names

    def default_index(current, suggestions):
        for candidate in (current, *suggestions[:1]):
            if candidate in column_names:
                return options.index(candidate)
        return 0

    with st.form("columns_form"):
        id_pick = st.selectbox(
            "Customer ID column", options,
            index=default_index(dataset["id_column"], profile["suggested_id_columns"]),
            help="Must contain a unique value for every customer.",
        )
        target_pick = st.selectbox(
            "Churn target column", options,
            index=default_index(dataset["target_column"], profile["suggested_target_columns"]),
            help="Must have exactly two values, such as Yes/No.",
        )
        saved = st.form_submit_button("Save column choice")
    st.caption(f"Suggested ID columns: {', '.join(profile['suggested_id_columns']) or 'none'}  ·  "
               f"suggested targets: {', '.join(profile['suggested_target_columns'][:3]) or 'none'}")
    if saved:
        updated = session.safe_call(
            client.update_columns, dataset["id"],
            None if id_pick == NONE_LABEL else id_pick,
            None if target_pick == NONE_LABEL else target_pick,
        )
        if updated:
            session.set_active_dataset(updated)
            session.flash("Column choice saved.")
            st.rerun()

with tab_delete:
    st.warning("Deleting removes the dataset, its cleaned copy, trained models, predictions "
               "and segments. This cannot be undone.")
    confirmed = st.checkbox("I understand this is permanent", key=f"confirm_delete_{dataset['id']}")
    if st.button("Delete dataset", type="primary", disabled=not confirmed):
        if session.safe_call(client.delete_dataset, dataset["id"]):
            session.drop_dataset(dataset["id"])
            session.flash("Dataset deleted.")
            st.rerun()