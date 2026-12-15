"""Thin HTTP client for the FastAPI backend.
No Streamlit imports here, so it can be tested from a plain Python script."""

import requests

DEFAULT_TIMEOUT = 30   # seconds
UPLOAD_TIMEOUT = 120


class ApiError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code  # 0 means "could not reach the API at all"
        self.message = message


class AuthExpired(ApiError):
    """A protected call was rejected with 401: the token is missing, invalid or expired."""


def _message_from(response: requests.Response) -> str:
    """Turn an error response from FastAPI into one readable sentence."""
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None

    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):  # request validation errors (HTTP 422)
        parts = []
        for item in detail:
            if isinstance(item, dict):
                field = ".".join(str(p) for p in item.get("loc", [])[1:]) or "input"
                parts.append(f"{field}: {item.get('msg', 'invalid value')}")
        if parts:
            return "; ".join(parts)
    return f"The request failed (HTTP {response.status_code})."


class ApiClient:
    def __init__(self, base_url: str, token: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _request(self, method: str, path: str, *, authenticated: bool = True,
                 timeout: int = DEFAULT_TIMEOUT, **kwargs) -> requests.Response:
        headers = kwargs.pop("headers", {})
        if authenticated and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            response = requests.request(
                method, f"{self.base_url}{path}", headers=headers, timeout=timeout, **kwargs
            )
        except requests.ConnectionError:
            raise ApiError(0, f"Cannot reach the API at {self.base_url}. Is the backend running?")
        except requests.Timeout:
            raise ApiError(0, "The API took too long to respond.")
        except requests.RequestException:
            raise ApiError(0, "A network error occurred while contacting the API.")

        if response.status_code == 401 and authenticated:
            raise AuthExpired(401, "Your session has expired. Please log in again.")
        if not response.ok:
            raise ApiError(response.status_code, _message_from(response))
        return response

    # ---- system and authentication ----
    def health(self) -> dict:
        return self._request("GET", "/health", authenticated=False).json()

    def register(self, username: str, email: str, password: str) -> dict:
        body = {"username": username, "email": email, "password": password}
        return self._request("POST", "/api/auth/register", authenticated=False, json=body).json()

    def login(self, username: str, password: str) -> str:
        response = self._request(
            "POST", "/api/auth/login", authenticated=False,
            data={"username": username, "password": password},  # sent as a form, not JSON
        )
        return response.json()["access_token"]

    def me(self) -> dict:
        return self._request("GET", "/api/auth/me").json()

    # ---- datasets ----
    def list_datasets(self, page: int = 1, page_size: int = 20) -> dict:
        params = {"page": page, "page_size": page_size}
        return self._request("GET", "/api/datasets", params=params).json()

    def get_dataset(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/datasets/{dataset_id}").json()

    def get_profile(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/datasets/{dataset_id}/profile").json()

    def upload_dataset(self, filename: str, content: bytes, dataset_name: str | None = None,
                       id_column: str | None = None, target_column: str | None = None) -> dict:
        form = {"dataset_name": dataset_name, "id_column": id_column, "target_column": target_column}
        response = self._request(
            "POST", "/api/datasets/upload",
            files={"file": (filename, content, "text/csv")},
            data={key: value for key, value in form.items() if value},
            timeout=UPLOAD_TIMEOUT,
        )
        return response.json()

    def update_columns(self, dataset_id: int, id_column: str | None, target_column: str | None) -> dict:
        body = {"id_column": id_column, "target_column": target_column}  # null clears a choice
        return self._request("PATCH", f"/api/datasets/{dataset_id}/columns", json=body).json()

    def delete_dataset(self, dataset_id: int) -> bool:
        self._request("DELETE", f"/api/datasets/{dataset_id}")
        return True

        # ---- preprocessing ----
    def clean_dataset(self, dataset_id: int, remove_duplicates: bool = True,
                      convert_numeric_text: bool = True, drop_columns: list[str] | None = None,
                      dry_run: bool = False) -> dict:
        body = {
            "remove_duplicates": remove_duplicates,
            "convert_numeric_text": convert_numeric_text,
            "drop_columns": drop_columns or [],
            "dry_run": dry_run,
        }
        return self._request(
            "POST", f"/api/preprocessing/{dataset_id}/clean", json=body, timeout=UPLOAD_TIMEOUT
        ).json()

    def get_cleaning_report(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/preprocessing/{dataset_id}/report").json()

    # ---- analytics ----
    def get_overview(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/analytics/{dataset_id}/overview").json()

    def get_summary(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/analytics/{dataset_id}/summary").json()

    def get_correlation(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/analytics/{dataset_id}/correlation").json()

    def get_distributions(self, dataset_id: int) -> dict:
        return self._request("GET", f"/api/analytics/{dataset_id}/distributions").json()