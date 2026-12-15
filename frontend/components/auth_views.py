"""The login / registration screen."""

import streamlit as st

from frontend import config
from frontend.services import session
from frontend.services.api_client import ApiClient, ApiError


def render_login() -> None:
    st.title("📊 AI-Powered Customer Intelligence System")
    st.caption("Upload customer data, predict churn, segment customers and get actionable insights.")

    notice = st.session_state.pop("login_notice", None)
    if notice:
        st.info(notice)

    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username or email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")
        if submitted:
            if not username or not password:
                st.error("Enter both your username and your password.")
            else:
                try:
                    with st.spinner("Logging in..."):
                        session.log_in(username, password)
                except ApiError as error:
                    st.error(error.message)
                else:
                    st.rerun()

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("Username", help="3-50 characters: letters, numbers, underscores")
            email = st.text_input("Email")
            new_password = st.text_input("Password", type="password", help="At least 8 characters")
            confirm = st.text_input("Confirm password", type="password")
            created = st.form_submit_button("Create account")
        if created:
            if new_password != confirm:
                st.error("The passwords do not match.")
            else:
                try:
                    with st.spinner("Creating your account..."):
                        ApiClient(config.API_BASE_URL).register(new_username, email, new_password)
                        session.log_in(new_username, new_password)
                except ApiError as error:
                    st.error(error.message)
                else:
                    st.rerun()