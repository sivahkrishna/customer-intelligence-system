"""Session-state helpers. All Streamlit session logic lives here."""

import streamlit as st

from frontend import config
from frontend.services.api_client import ApiClient, ApiError, AuthExpired

SESSION_KEYS = ("token", "user", "active_dataset", "api_cache", "cleaning_previews", "risk_thresholds")
DEFAULT_RISK = {"low": 0.30, "high": 0.60}


def init_state() -> None:
    st.session_state.setdefault("api_cache", {})
    st.session_state.setdefault("cleaning_previews", {})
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


def require_active_dataset() -> dict:
    """For pages that need a dataset: show a hint and stop the page if none is selected."""
    dataset = fetch_active_dataset()
    if dataset is None:
        st.info("Select a dataset first on the **Datasets** page.")
        st.page_link("pages/2_Datasets.py", label="Go to Datasets", icon="📁")
        st.stop()
    return dataset


# ---- a small cache, because Streamlit reruns the page on every click ----
def get_cached(kind: str, dataset_id: int, loader, *, spinner: str = "Loading..."):
    """Return cached API data for (kind, dataset), calling loader(dataset_id) on a miss."""
    cache = st.session_state.setdefault("api_cache", {})
    key = (kind, dataset_id)
    if key not in cache:
        with st.spinner(spinner):
            result = safe_call(loader, dataset_id)
        if result is None:
            return None
        cache[key] = result
    return cache[key]

def get_optional_cached(kind: str, dataset_id: int, loader, *, spinner: str = "Loading..."):
    """Like get_cached, but a 404 means 'nothing here yet' (returns None, no error shown)."""
    cache = st.session_state.setdefault("api_cache", {})
    key = (kind, dataset_id)
    if key not in cache:
        try:
            with st.spinner(spinner):
                cache[key] = loader(dataset_id)
        except AuthExpired:
            expire_session()
        except ApiError as error:
            if error.status_code != 404:
                st.error(error.message)
            return None
    return cache[key]


def store_cached(kind: str, dataset_id: int, value) -> None:
    st.session_state.setdefault("api_cache", {})[(kind, dataset_id)] = value

def clear_cached(kind: str, dataset_id: int) -> None:
    """Forget one cached item (for example after new predictions were saved)."""
    st.session_state.get("api_cache", {}).pop((kind, dataset_id), None)


def clear_dataset_cache(dataset_id: int) -> None:
    """Forget everything cached for a dataset (call after anything that changes its data)."""
    cache = st.session_state.get("api_cache", {})
    for key in [k for k in cache if k[1] == dataset_id]:
        cache.pop(key)
    st.session_state.get("cleaning_previews", {}).pop(dataset_id, None)


def get_profile(dataset_id: int) -> dict | None:
    return get_cached("profile", dataset_id, get_client().get_profile, spinner="Analysing the dataset...")


def drop_dataset(dataset_id: int) -> None:
    clear_dataset_cache(dataset_id)
    set_active_dataset(None)


# ---- risk thresholds: business rules the user can tune (used by the prediction page later) ----
def get_risk_thresholds() -> tuple[float, float]:
    risk = st.session_state.get("risk_thresholds", DEFAULT_RISK)
    return risk["low"], risk["high"]


def set_risk_thresholds(low: float, high: float) -> None:
    st.session_state["risk_thresholds"] = {"low": low, "high": high}