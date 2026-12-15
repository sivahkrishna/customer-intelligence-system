"""Application settings, loaded from environment variables and the .env file."""

from pathlib import Path
from pydantic import Literal,
from pydantic import Field, field_validator ,SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # config.py -> app -> backend -> root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str
    environment: str = "development"
    sql_echo: bool = False

    secret_key: str = Field(min_length=32)
    access_token_expire_minutes: int = Field(default=60, gt=0)
    upload_dir: Path = PROJECT_ROOT / "storage" / "uploads"
    max_upload_mb: int = Field(default=20, gt=0, le=200)
    model_dir: Path = PROJECT_ROOT / "storage" / "models"

    llm_provider: Literal["none", "demo", "anthropic", "openai"] = "none"
    llm_api_key: SecretStr | None = None     # SecretStr never shows its value in logs or repr
    llm_model: str = ""
    llm_timeout_seconds: int = Field(default=30, gt=0, le=120)

    @field_validator("secret_key")
    @classmethod
    def reject_placeholder_secret(cls, value: str) -> str:
        if value.startswith("CHANGE_ME"):
            raise ValueError("SECRET_KEY still has the placeholder value; generate a real one.")
        return value


settings = Settings()