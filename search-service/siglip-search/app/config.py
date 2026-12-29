"""Configuration management for the SigLIP 2 Search Service."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


SERVICE_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(SERVICE_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "SigLIP2 Search Service"
    app_version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8088
    log_level: str = "INFO"
    load_on_startup: bool = True

    # CORS
    cors_origins: List[str] = ["*"]

    # Model & Checkpoint
    base_model_name: str = "google/siglip2-so400m-patch14-224"
    checkpoint_path: str = "model/best_seed43.pt"
    device: str = "auto"  # "auto", "cuda", "cpu"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target_modules: List[str] = [
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "fc1",
        "fc2",
    ]

    # FAISS Database
    faiss_db_dir: str = "faiss_db"
    faiss_index_filename: str = "product_siglip2.index"
    metadata_csv_filename: str = "metadata.csv"
    db_config_filename: str = "config.json"

    # Search defaults
    default_top_k: int = 10
    max_top_k: int = 100
    image_download_timeout: float = 15.0

    def resolve_path(self, path_str: str) -> Path:
        """Resolve a relative path against the service root directory."""
        path = Path(path_str)
        if path.is_absolute():
            return path
        return (SERVICE_ROOT / path).resolve()


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

