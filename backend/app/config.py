"""Application settings, loaded from environment variables and the .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # config.py -> app -> backend -> root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str            # required: the app refuses to start without it
    environment: str = "development"
    sql_echo: bool = False       # True prints every SQL statement (great for learning)


settings = Settings()