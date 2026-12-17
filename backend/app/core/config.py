"""Application configuration loaded from environment variables and defaults."""

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    APP_NAME: str = "AI-Based Road Surface Damage Analysis and Monitoring System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    DATABASE_URL: str = f"sqlite:///{(BACKEND_ROOT / 'road_damage.db').as_posix()}"

    UPLOAD_DIR: str = "uploads"
    PROCESSED_DIR: str = "processed"
    REPORTS_DIR: str = "reports"
    WEIGHTS_DIR: str = "weights"

    MODEL_WEIGHTS_PATH: str = "weights/road_damage_yolov8.pt"
    CLASS_MAPPING_PATH: str = "weights/class_mapping.json"
    MODEL_METRICS_PATH: str = "weights/metrics.json"

    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.45
    MAX_INFERENCE_DIM: int = 1280
    TILE_SIZE: int = 640
    TILE_OVERLAP: float = 0.25
    MAX_DETECTIONS: int = 100
    INFERENCE_DEVICE: str = "auto"
    ENABLE_TILED_INFERENCE: bool = True
    ENABLE_ROAD_MASKING: bool = True
    ENABLE_CV_HYBRID: bool = True

    MAX_IMAGE_SIZE_MB: int = 20
    MAX_VIDEO_SIZE_MB: int = 150
    ENABLE_DENOISE: bool = True
    ENABLE_CLAHE: bool = True
    DEFAULT_FRAME_SAMPLE_RATE: int = 5

    CORS_ORIGINS: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a configured directory or file path against the backend root."""
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return (BACKEND_ROOT / p).resolve()

    @property
    def upload_path(self) -> Path:
        return self.resolve_path(self.UPLOAD_DIR)

    @property
    def processed_path(self) -> Path:
        return self.resolve_path(self.PROCESSED_DIR)

    @property
    def reports_path(self) -> Path:
        return self.resolve_path(self.REPORTS_DIR)

    @property
    def weights_path(self) -> Path:
        return self.resolve_path(self.WEIGHTS_DIR)

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        """Create required storage directories if they do not exist."""
        for directory in (
            self.upload_path,
            self.processed_path,
            self.reports_path,
            self.weights_path,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
