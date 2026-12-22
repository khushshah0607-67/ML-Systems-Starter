from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file = ".env", extra = "ignore")

    app_env: str = "dev"
    model_path: Path = Path("artifacts/model.joblib")
    log_level: str = "INFO"

settings = Settings() 