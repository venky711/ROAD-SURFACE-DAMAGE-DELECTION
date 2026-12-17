"""SQLAlchemy model for stored road surface damage analysis records."""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class AnalysisRecord(Base):
    """Persisted result of an image or video road surface damage analysis."""

    __tablename__ = "analysis_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    analysis_code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    media_type: Mapped[str] = mapped_column(String(16), index=True)  # "image" | "video"
    original_filename: Mapped[str] = mapped_column(String(255))

    stored_original_path: Mapped[str] = mapped_column(String(512))
    preprocessed_path: Mapped[str] = mapped_column(String(512), default="")
    processed_path: Mapped[str] = mapped_column(String(512))
    report_path: Mapped[str] = mapped_column(String(512), default="")

    total_detections: Mapped[int] = mapped_column(Integer, default=0)
    frame_level_detections: Mapped[int] = mapped_column(Integer, default=0)
    unique_damage_observations: Mapped[int] = mapped_column(Integer, default=0)

    primary_category: Mapped[str] = mapped_column(String(64), default="None", index=True)
    overall_severity: Mapped[str] = mapped_column(String(16), default="NONE", index=True)
    average_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    damaged_area_percentage: Mapped[float] = mapped_column(Float, default=0.0)

    category_counts_json: Mapped[str] = mapped_column(Text, default="{}")
    severity_counts_json: Mapped[str] = mapped_column(Text, default="{}")
    detections_json: Mapped[str] = mapped_column(Text, default="[]")
    recommendations_json: Mapped[str] = mapped_column(Text, default="[]")
    processing_metadata_json: Mapped[str] = mapped_column(Text, default="{}")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
