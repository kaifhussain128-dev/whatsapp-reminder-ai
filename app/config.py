from functools import lru_cache
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    WHATSAPP_TOKEN: str
    PHONE_NUMBER_ID: str
    WHATSAPP_APP_SECRET: str = ""
    ALLOW_UNSIGNED_WEBHOOKS: bool = False
    WEBHOOK_VERIFY_TOKEN: str
    GRAPH_API_VERSION: str = "v27.0"

    WHATSAPP_TEMPLATE_NAME: str = "reminder_alert"
    WHATSAPP_TEMPLATE_LANG: str = "en_US"

    GEMINI_API_KEY: str
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"

    DATABASE_URL: str = "sqlite:///./reminders.db"
    DEFAULT_TIMEZONE: str = "Asia/Kolkata"
    SCHEDULER_INTERVAL_SECONDS: int = 20

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        if isinstance(value, str) and value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql://", 1)
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
