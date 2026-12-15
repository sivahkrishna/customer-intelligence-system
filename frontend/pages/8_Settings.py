"""Page: settings (profile, risk thresholds, API connection)."""

import streamlit as st

from frontend import config
from frontend.services import session

client = session.get_client()

st.title("⚙️ Settings")

# ---------------------------------------------------------------- profile
st.subheader("Your profile")
user = session.safe_call(client.me)
if user:
    st.session_state["user"] = user
    left, middle, right = st.columns(3)
    left.metric("Username", user["username"])
    middle.metric("Email", user["email"])
    right.metric("Member since", user["created_at"][:10])

# ---------------------------------------------------------------- model configuration
st.subheader("Risk categories")
st.caption("These thresholds are **business rules, not statistical standards**. A company with a large "
           "retention budget might call everything above 0.25 'High'. They change the category "
           "shown for a customer, never the underlying churn probability.")
current_low, current_high = session.get_risk_thresholds()
with st.form("risk_form"):
    low = st.slider("Low risk below", 0.05, 0.95, current_low, 0.05)
    high = st.slider("High risk from", 0.05, 0.95, current_high, 0.05)
    saved = st.form_submit_button("Save thresholds")
if saved:
    if low >= high:
        st.error("The low threshold must be smaller than the high threshold.")
    else:
        session.set_risk_thresholds(low, high)
        st.success(f"Saved for this session: Low < {low:.2f} ≤ Medium < {high:.2f} ≤ High")
st.caption(f"Currently: Low < {current_low:.2f} ≤ Medium < {current_high:.2f} ≤ High")

# ---------------------------------------------------------------- application
st.subheader("Application")
st.write(f"API address: `{config.API_BASE_URL}`")
if st.button("Check connection"):
    health = session.safe_call(client.health)
    if health:
        st.success(f"Backend status: {health.get('status')}, database: {health.get('database')}")

ai_status = session.safe_call(client.get_insight_status)
if ai_status:
    st.write(f"AI provider: `{ai_status['provider']}` "
             f"({'configured' if ai_status['configured'] else 'not configured: template insights only'})")