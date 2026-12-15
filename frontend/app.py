"""Streamlit entry point. Run from the project root:

    python -m streamlit run frontend/app.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # lets pages import "frontend.…"
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.components.auth_views import render_login  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402
from frontend.services import session  # noqa: E402

st.set_page_config(page_title="Customer Intelligence", page_icon="📊", layout="wide")
session.init_state()

if session.is_logged_in():
    navigation = st.navigation([
        st.Page("pages/2_Datasets.py", title="Datasets", icon="📁", default=True),
        st.Page("pages/3_Data_Cleaning.py", title="Data Cleaning", icon="🧹"),
        st.Page("pages/4_Exploratory_Analysis.py", title="Exploratory Analysis", icon="🔍"),
        st.Page("pages/5_Churn_Prediction.py", title="Churn Prediction", icon="🎯"),
        st.Page("pages/6_Customer_Segmentation.py", title="Customer Segmentation", icon="👥"),
        st.Page("pages/7_AI_Insights.py", title="AI Insights", icon="🤖"),
        st.Page("pages/8_Settings.py", title="Settings", icon="⚙️"),
    ])
    render_sidebar()
else:
    navigation = st.navigation([st.Page(render_login, title="Log in", icon="🔐")])

navigation.run()