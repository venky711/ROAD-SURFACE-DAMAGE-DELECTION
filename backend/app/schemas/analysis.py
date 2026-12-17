"""Pydantic schemas for API requests, responses, health checks, and analytics."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    """Single detected road surface damage instance."""

    id: int
    category: str
    raw_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: List[float]  # [x1, y1, x2, y2] in original media coordinates
    area_percentage: float
    severity: str
    severity_score: float
    source: Optional[str] = "yolo"
    track_id: Optional[int] = None
    frames_observed: Optional[int] = None


class RecommendationItem(BaseModel):
    """Preliminary inspection recommendation generated from detected damage."""

    category: str
    severity: str
    title: str
    action: str
    priority: str


class AnalysisResponse(BaseModel):
    """Complete analysis payload returned for image, video, and history endpoints."""

    id: int
    analysis_code: str
    media_type: str
    original_filename: str
    original_url: str
    preprocessed_url: Optional[str] = None
    road_overlay_url: Optional[str] = None
    mask_overlay_url: Optional[str] = None
    processed_url: str
    report_url: Optional[str] = None

    total_detections: int
    frame_level_detections: int = 0
    unique_damage_observations: int = 0

    primary_category: str
    overall_severity: str
    average_confidence: float
    damaged_area_percentage: float

    category_counts: Dict[str, int]
    severity_counts: Dict[str, int]
    detections: List[DetectionItem]
    recommendations: List[RecommendationItem]
    processing_metadata: Dict[str, Any]
    disclaimer: str
    created_at: datetime


class HistoryListResponse(BaseModel):
    """Paginated history response."""

    total: int
    items: List[AnalysisResponse]


class DailyActivityPoint(BaseModel):
    """Daily analysis and damage detection count."""

    date: str
    analyses: int
    damages: int


class DashboardStatsResponse(BaseModel):
    """Aggregated statistics for the overview dashboard and analytics views."""

    total_images_analysed: int
    total_videos_analysed: int
    total_analyses: int
    total_damage_detected: int
    high_critical_cases: int
    average_detection_confidence: float
    category_distribution: Dict[str, int]
    severity_distribution: Dict[str, int]
    media_type_stats: Dict[str, Dict[str, int]]
    daily_activity: List[DailyActivityPoint]
    recent_activity: List[AnalysisResponse]


class ModelStatusResponse(BaseModel):
    """Current YOLO model configuration and readiness status."""

    model_configured: bool
    model_loaded: bool
    weights_path: str
    weights_exists: bool
    device: str
    model_task: str = "detect"
    model_input_size: int = 640
    model_params: int = 0
    training_dataset: str = "Unknown"
    raw_classes: Dict[int, str]
    canonical_classes: List[str]
    status_message: str
    metrics: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    """API health and system dependency check."""

    status: str
    app_name: str
    version: str
    opencv_version: str
    ultralytics_available: bool
    database_connected: bool
    model: ModelStatusResponse


class RuntimeSettingsUpdate(BaseModel):
    """Editable runtime inference, tiling, road masking, & preprocessing settings."""

    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou_threshold: Optional[float] = Field(default=None, ge=0.10, le=0.95)
    max_inference_dim: Optional[int] = Field(default=None, ge=320, le=3840)
    tile_size: Optional[int] = Field(default=None, ge=320, le=1280)
    tile_overlap: Optional[float] = Field(default=None, ge=0.0, le=0.60)
    max_detections: Optional[int] = Field(default=None, ge=5, le=300)
    inference_device: Optional[str] = None
    enable_tiled_inference: Optional[bool] = None
    enable_road_masking: Optional[bool] = None
    enable_cv_hybrid: Optional[bool] = None
    enable_denoise: Optional[bool] = None
    enable_clahe: Optional[bool] = None
    frame_sample_rate: Optional[int] = Field(default=None, ge=1, le=60)
    model_weights_path: Optional[str] = None
    severity_low_max: Optional[float] = Field(default=None, ge=0.05, le=0.60)
    severity_medium_max: Optional[float] = Field(default=None, ge=0.10, le=0.80)
    severity_high_max: Optional[float] = Field(default=None, ge=0.15, le=0.98)


class RuntimeSettingsResponse(BaseModel):
    """Current persisted runtime settings."""

    confidence_threshold: float
    iou_threshold: float
    max_inference_dim: int
    tile_size: int
    tile_overlap: float
    max_detections: int
    inference_device: str
    enable_tiled_inference: bool
    enable_road_masking: bool
    enable_cv_hybrid: bool
    enable_denoise: bool
    enable_clahe: bool
    frame_sample_rate: int
    model_weights_path: str
    severity_low_max: float
    severity_medium_max: float
    severity_high_max: float
