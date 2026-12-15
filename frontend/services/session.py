"""Session-state helpers. All Streamlit session logic lives here."""

import streamlit as st

from frontend import config
from frontend.services.api_client import ApiClient, ApiError, AuthExpired

SESSION_KEYS = ("token", "user", "active_dataset", "profiles", "risk_thresholds")
DEFAULT_RISK = {"low": 0.30, "high": 0.60}


def init_state() -> None:
    st.session_state.setdefault("profiles", {})
    st.session_state.setdefault("upload_counter", 0)


def is_logged_in() -> bool:
    return bool(st.session_state.get("token"))


def get_client() -> ApiClient:
    return ApiClient(config.API_BASE_URL, st.session_state.get("token"))


def log_in(username: str, password: str) -> None:
    """Raises ApiError on failure. The password is never stored; only the token is."""
    token = ApiClient(config.API_BASE_URL).login(username, password)
    st.session_state["token"] = token
    st.session_state["user"] = ApiClient(config.API_BASE_URL, token).me()


def log_out(notice: str | None = None) -> None:
    for key in SESSION_KEYS:
        st.session_state.pop(key, None)
    init_state()
    if notice:
        st.session_state["login_notice"] = notice


def expire_session() -> None:
    log_out("Your session has expired. Please log in again.")
    st.rerun()


def safe_call(func, *args, **kwargs):
    """Run an API call and show a friendly error instead of a traceback.
    Returns None when the call fails."""
    try:
        return func(*args, **kwargs)
    except AuthExpired:
        expire_session()
    except ApiError as error:
        st.error(error.message)
    return None


# ---- one-time messages shown after a rerun ----
def flash(message: str) -> None:
    st.session_state["flash"] = message


def show_flash() -> None:
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message)


# ---- the dataset the user is working on (shared by all pages) ----
def set_active_dataset(dataset: dict | None) -> None:
    st.session_state["active_dataset"] = dataset


def fetch_active_dataset() -> dict | None:
    """A fresh copy of the active dataset. If it no longer exists (404), the selection is cleared."""
    active = st.session_state.get("active_dataset")
    if not active:
        return None
    try:
        dataset = get_client().get_dataset(active["id"])
    except AuthExpired:
        expire_session()
    except ApiError as error:
        if error.status_code == 404:
            set_active_dataset(None)
            st.rerun()
        st.error(error.message)
        return None
    set_active_dataset(dataset)
    return dataset


def get_profile(dataset_id: int, force: bool = False) -> dict | None:
    """The dataset profile, fetched once and remembered, because the script reruns on every click."""
    profiles = st.session_state.setdefault("profiles", {})
    if force or dataset_id not in profiles:
        with st.spinner("Analysing the dataset..."):
            profile = safe_call(get_client().get_profile, dataset_id)
        if profile is None:
            return None
        profiles[dataset_id] = profile
    return profiles[dataset_id]


def drop_dataset(dataset_id: int) -> None:
    st.session_state.get("profiles", {}).pop(dataset_id, None)
    set_active_dataset(None)


# ---- risk thresholds: business rules the user can tune (used by the prediction page later) ----
def get_risk_thresholds() -> tuple[float, float]:
    risk = st.session_state.get("risk_thresholds", DEFAULT_RISK)
    return risk["low"], risk["high"]


def set_risk_thresholds(low: float, high: float) -> None:
    st.session_state["risk_thresholds"] = {"low": low, "high": high}