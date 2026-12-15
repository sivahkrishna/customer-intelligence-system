"""Sidebar content shown below the page navigation when logged in."""

import streamlit as st

from frontend.services import session


def render_sidebar() -> None:
    with st.sidebar:
        st.divider()
        user = st.session_state.get("user") or {}
        st.caption(f"Signed in as **{user.get('username', '?')}**")

        dataset = st.session_state.get("active_dataset")
        if dataset:
            st.caption(f"Active dataset: **{dataset['dataset_name']}**")
        else:
            st.caption("No dataset selected yet.")

        if st.button("Log out"):
            session.log_out("You have been logged out.")
            st.rerun()