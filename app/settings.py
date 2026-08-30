from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_backend: str = "onnx"
    model_path: Path = Path("models")
    model_version: str = "0.1.0"
    log_level: str = "INFO"
    max_text_length: int = 10_000

    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()
