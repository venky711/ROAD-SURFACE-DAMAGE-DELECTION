"""ORM-to-Pydantic serialization helpers."""

import json
from pathlib import Path
from typing import Any, Dict, List

from app.models.analysis import AnalysisRecord
from app.schemas.analysis import AnalysisResponse
from app.services.severity_service import SEVERITY_DISCLAIMER


def _safe_json_loads(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw) if raw else fallback
    except Exception:
        return fallback


def _to_media_url(folder: str, path_str: str) -> str:
    if not path_str:
        return ""
    filename = Path(path_str).name
    return f"/api/media/{folder}/{filename}"


def serialize_record(record: AnalysisRecord) -> AnalysisResponse:
    """Convert an AnalysisRecord ORM row into an API AnalysisResponse."""
    category_counts: Dict[str, int] = _safe_json_loads(record.category_counts_json, {})
    severity_counts: Dict[str, int] = _safe_json_loads(record.severity_counts_json, {})
    detections: List[Dict[str, Any]] = _safe_json_loads(record.detections_json, [])
    recommendations: List[Dict[str, str]] = _safe_json_loads(record.recommendations_json, [])
    processing_metadata: Dict[str, Any] = _safe_json_loads(record.processing_metadata_json, {})

    pre_url = (
        _to_media_url("processed", record.preprocessed_path)
        if record.preprocessed_path
        else None
    )
    road_overlay_name = processing_metadata.get("road_overlay_filename")
    mask_overlay_name = processing_metadata.get("mask_overlay_filename")
    road_overlay_url = (
        f"/api/media/processed/{road_overlay_name}" if road_overlay_name else None
    )
    mask_overlay_url = (
        f"/api/media/processed/{mask_overlay_name}" if mask_overlay_name else None
    )
    report_url = f"/api/reports/{record.id}" if record.media_type == "image" else None

    return AnalysisResponse(
        id=record.id,
        analysis_code=record.analysis_code,
        media_type=record.media_type,
        original_filename=record.original_filename,
        original_url=_to_media_url("uploads", record.stored_original_path),
        preprocessed_url=pre_url,
        road_overlay_url=road_overlay_url,
        mask_overlay_url=mask_overlay_url,
        processed_url=_to_media_url("processed", record.processed_path),
        report_url=report_url,
        total_detections=record.total_detections,
        frame_level_detections=record.frame_level_detections,
        unique_damage_observations=record.unique_damage_observations,
        primary_category=record.primary_category,
        overall_severity=record.overall_severity,
        average_confidence=round(record.average_confidence, 4),
        damaged_area_percentage=round(record.damaged_area_percentage, 2),
        category_counts=category_counts,
        severity_counts=severity_counts,
        detections=detections,
        recommendations=recommendations,
        processing_metadata=processing_metadata,
        disclaimer=SEVERITY_DISCLAIMER,
        created_at=record.created_at,
    )
