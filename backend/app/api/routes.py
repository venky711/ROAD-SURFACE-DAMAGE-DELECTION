"""FastAPI routes for road surface damage analysis, history, reports, and settings."""

import json
import mimetypes
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import desc, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.settings_store import load_runtime_settings, save_runtime_settings
from app.models.analysis import AnalysisRecord
from app.schemas.analysis import (
    AnalysisResponse,
    DailyActivityPoint,
    DashboardStatsResponse,
    HealthResponse,
    HistoryListResponse,
    ModelStatusResponse,
    RuntimeSettingsResponse,
    RuntimeSettingsUpdate,
)
from app.services.detector_service import (
    CANONICAL_CATEGORIES,
    ULTRALYTICS_AVAILABLE,
    ModelNotConfiguredError,
    detector_service,
)
from app.services.image_processor import preprocess_image_file
from app.services.report_service import generate_analysis_pdf
from app.services.video_processor import get_video_progress, process_video_file
from app.utils.file_validation import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    save_validated_upload,
)
from app.utils.serializers import serialize_record


router = APIRouter(prefix="/api", tags=["Road Damage Analysis"])


def _generate_analysis_code(prefix: str = "RDA") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:5].upper()
    return f"{prefix}-{stamp}-{suffix}"


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Return system health, dependency versions, DB connectivity, and model readiness."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    model_status = detector_service.get_status()
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        opencv_version=cv2.__version__,
        ultralytics_available=ULTRALYTICS_AVAILABLE,
        database_connected=db_ok,
        model=ModelStatusResponse(**model_status),
    )


@router.post("/analyze/image", response_model=AnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = Form(default=None),
    iou_threshold: Optional[float] = Form(default=None),
    enable_denoise: Optional[bool] = Form(default=None),
    enable_clahe: Optional[bool] = Form(default=None),
    enable_tiled_inference: Optional[bool] = Form(default=None),
    enable_road_masking: Optional[bool] = Form(default=None),
    enable_cv_hybrid: Optional[bool] = Form(default=None),
    db: Session = Depends(get_db),
) -> AnalysisResponse:
    """Upload and analyze a road image using OpenCV preprocessing and YOLO detection."""
    settings.ensure_directories()

    saved_path, orig_filename, file_size_bytes = await save_validated_upload(
        upload=file,
        dest_dir=settings.upload_path,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        max_size_mb=settings.MAX_IMAGE_SIZE_MB,
        kind_label="image",
    )

    try:
        detector_service.ensure_loaded()
    except ModelNotConfiguredError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_CONFIGURED",
                "message": str(exc),
                "setup_steps": [
                    "Run 'python training/download_pretrained.py' to fetch open-source RDD2022 YOLOv8 weights, OR",
                    "Train your own model with 'python training/train.py --data dataset/rdd2022.yaml', OR",
                    "Place compatible '.pt' weights at the configured MODEL_WEIGHTS_PATH in backend/weights/.",
                ],
            },
        )

    from dataclasses import replace

    cfg = load_runtime_settings()
    use_denoise = cfg.enable_denoise if enable_denoise is None else enable_denoise
    use_clahe = cfg.enable_clahe if enable_clahe is None else enable_clahe
    run_cfg = replace(
        cfg,
        enable_tiled_inference=cfg.enable_tiled_inference
        if enable_tiled_inference is None
        else enable_tiled_inference,
        enable_road_masking=cfg.enable_road_masking
        if enable_road_masking is None
        else enable_road_masking,
        enable_cv_hybrid=cfg.enable_cv_hybrid if enable_cv_hybrid is None else enable_cv_hybrid,
    )

    try:
        pre_res = preprocess_image_file(
            image_path=saved_path,
            max_inference_dim=run_cfg.max_inference_dim,
            enable_denoise=use_denoise,
            enable_clahe=use_clahe,
        )
        run_res = detector_service.detect_image(
            original_bgr=pre_res.original_bgr,
            inference_bgr=pre_res.enhanced_bgr,
            scale_x=pre_res.scale_x,
            scale_y=pre_res.scale_y,
            conf_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            runtime_cfg=run_cfg,
            full_road_analysis=True,
        )
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image analysis failed: {exc}",
        )

    stem = saved_path.stem
    preprocessed_file = settings.processed_path / f"{stem}_enhanced.jpg"
    annotated_file = settings.processed_path / f"{stem}_annotated.jpg"
    road_overlay_file = settings.processed_path / f"{stem}_road_region.jpg"
    mask_overlay_file = settings.processed_path / f"{stem}_mask_overlay.jpg"
    cv2.imwrite(str(preprocessed_file), pre_res.enhanced_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(annotated_file), run_res.annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if run_res.road_overlay_bgr is not None:
        cv2.imwrite(str(road_overlay_file), run_res.road_overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if run_res.mask_overlay_bgr is not None:
        cv2.imwrite(str(mask_overlay_file), run_res.mask_overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

    analysis_code = _generate_analysis_code("IMG")
    created_at = datetime.now(timezone.utc)
    metadata = {
        **pre_res.quality_metrics,
        **(run_res.area_metrics or {}),
        "inference_time_ms": run_res.inference_time_ms,
        "file_size_bytes": file_size_bytes,
        "confidence_threshold": confidence_threshold or run_cfg.confidence_threshold,
        "iou_threshold": iou_threshold or run_cfg.iou_threshold,
        "road_overlay_filename": road_overlay_file.name if road_overlay_file.exists() else "",
        "mask_overlay_filename": mask_overlay_file.name if mask_overlay_file.exists() else "",
    }

    report_file = settings.reports_path / f"{analysis_code}.pdf"
    try:
        generate_analysis_pdf(
            output_pdf_path=report_file,
            analysis_code=analysis_code,
            created_at=created_at,
            media_type="image",
            original_filename=orig_filename,
            original_image_path=saved_path,
            annotated_image_path=annotated_file,
            total_detections=len(run_res.detections),
            primary_category=run_res.primary_category,
            overall_severity=run_res.overall_severity,
            average_confidence=run_res.average_confidence,
            damaged_area_percentage=run_res.damaged_area_percentage,
            category_counts=run_res.category_counts,
            severity_counts=run_res.severity_counts,
            detections=run_res.detections,
            recommendations=run_res.recommendations,
            processing_metadata=metadata,
        )
    except Exception:
        report_file = Path("")

    record = AnalysisRecord(
        analysis_code=analysis_code,
        media_type="image",
        original_filename=orig_filename,
        stored_original_path=str(saved_path),
        preprocessed_path=str(preprocessed_file),
        processed_path=str(annotated_file),
        report_path=str(report_file) if report_file and report_file.exists() else "",
        total_detections=len(run_res.detections),
        frame_level_detections=len(run_res.detections),
        unique_damage_observations=len(run_res.detections),
        primary_category=run_res.primary_category,
        overall_severity=run_res.overall_severity,
        average_confidence=run_res.average_confidence,
        damaged_area_percentage=run_res.damaged_area_percentage,
        category_counts_json=json.dumps(run_res.category_counts),
        severity_counts_json=json.dumps(run_res.severity_counts),
        detections_json=json.dumps(run_res.detections),
        recommendations_json=json.dumps(run_res.recommendations),
        processing_metadata_json=json.dumps(metadata),
        created_at=created_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return serialize_record(record)


@router.get("/analyze/video/progress/{job_id}")
def video_analysis_progress(job_id: str) -> Dict:
    """Return real-time processing progress for an active or completed video job."""
    return get_video_progress(job_id)


@router.post("/analyze/video", response_model=AnalysisResponse)
async def analyze_video(
    file: UploadFile = File(...),
    frame_sample_rate: Optional[int] = Form(default=None),
    confidence_threshold: Optional[float] = Form(default=None),
    iou_threshold: Optional[float] = Form(default=None),
    job_id: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
) -> AnalysisResponse:
    """Upload and analyze a road video with configurable frame sampling and object tracking."""
    settings.ensure_directories()

    saved_path, orig_filename, file_size_bytes = await save_validated_upload(
        upload=file,
        dest_dir=settings.upload_path,
        allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
        max_size_mb=settings.MAX_VIDEO_SIZE_MB,
        kind_label="video",
    )

    try:
        detector_service.ensure_loaded()
    except ModelNotConfiguredError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_CONFIGURED",
                "message": str(exc),
                "setup_steps": [
                    "Run 'python training/download_pretrained.py' to fetch open-source RDD2022 YOLOv8 weights, OR",
                    "Train your own model with 'python training/train.py --data dataset/rdd2022.yaml', OR",
                    "Place compatible '.pt' weights at the configured MODEL_WEIGHTS_PATH in backend/weights/.",
                ],
            },
        )

    try:
        result = process_video_file(
            video_path=saved_path,
            output_dir=settings.processed_path,
            output_stem=f"{saved_path.stem}_annotated",
            frame_sample_rate=frame_sample_rate,
            conf_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            job_id=job_id,
        )
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Video analysis failed: {exc}",
        )

    analysis_code = _generate_analysis_code("VID")
    metadata = {
        **result["processing_metadata"],
        "file_size_bytes": file_size_bytes,
    }
    record = AnalysisRecord(
        analysis_code=analysis_code,
        media_type="video",
        original_filename=orig_filename,
        stored_original_path=str(saved_path),
        preprocessed_path="",
        processed_path=str(result["processed_path"]),
        report_path="",
        total_detections=result["unique_damage_observations"],
        frame_level_detections=result["frame_level_detections"],
        unique_damage_observations=result["unique_damage_observations"],
        primary_category=result["primary_category"],
        overall_severity=result["overall_severity"],
        average_confidence=result["average_confidence"],
        damaged_area_percentage=result["damaged_area_percentage"],
        category_counts_json=json.dumps(result["category_counts"]),
        severity_counts_json=json.dumps(result["severity_counts"]),
        detections_json=json.dumps(result["detections"]),
        recommendations_json=json.dumps(result["recommendations"]),
        processing_metadata_json=json.dumps(metadata),
        created_at=datetime.now(timezone.utc),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return serialize_record(record)


@router.get("/dashboard/stats", response_model=DashboardStatsResponse)
def get_dashboard_stats(db: Session = Depends(get_db)) -> DashboardStatsResponse:
    """Compute real aggregated analytics from persisted SQLite analysis records."""
    records: List[AnalysisRecord] = (
        db.query(AnalysisRecord).order_by(desc(AnalysisRecord.created_at)).all()
    )

    total_images = sum(1 for r in records if r.media_type == "image")
    total_videos = sum(1 for r in records if r.media_type == "video")
    total_damage = sum(r.total_detections for r in records)
    high_critical = sum(1 for r in records if r.overall_severity in {"HIGH", "CRITICAL"})

    conf_records = [r.average_confidence for r in records if r.total_detections > 0]
    avg_conf = round(sum(conf_records) / len(conf_records), 4) if conf_records else 0.0

    category_dist: Dict[str, int] = {cat: 0 for cat in CANONICAL_CATEGORIES}
    severity_dist: Dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    daily_map: Dict[str, Dict[str, int]] = defaultdict(lambda: {"analyses": 0, "damages": 0})

    for r in records:
        try:
            cats = json.loads(r.category_counts_json or "{}")
            for k, v in cats.items():
                norm_k = "Surface deterioration" if k == "Other surface damage" else k
                if norm_k in category_dist or int(v) > 0:
                    category_dist[norm_k] = category_dist.get(norm_k, 0) + int(v)
        except Exception:
            pass
        try:
            sevs = json.loads(r.severity_counts_json or "{}")
            for k, v in sevs.items():
                if k in severity_dist:
                    severity_dist[k] += int(v)
        except Exception:
            pass
        day_key = r.created_at.strftime("%Y-%m-%d")
        daily_map[day_key]["analyses"] += 1
        daily_map[day_key]["damages"] += int(r.total_detections)

    # Always provide an ordered 7-day window ending today so charts stay clean
    today = datetime.now(timezone.utc).date()
    daily_activity: List[DailyActivityPoint] = []
    for offset in range(6, -1, -1):
        d = (today - timedelta(days=offset)).strftime("%Y-%m-%d")
        entry = daily_map.get(d, {"analyses": 0, "damages": 0})
        daily_activity.append(
            DailyActivityPoint(date=d, analyses=entry["analyses"], damages=entry["damages"])
        )

    img_damages = sum(r.total_detections for r in records if r.media_type == "image")
    vid_damages = sum(r.total_detections for r in records if r.media_type == "video")
    media_stats = {
        "image": {"analyses": total_images, "damages": img_damages},
        "video": {"analyses": total_videos, "damages": vid_damages},
    }

    recent = [serialize_record(r) for r in records[:8]]

    return DashboardStatsResponse(
        total_images_analysed=total_images,
        total_videos_analysed=total_videos,
        total_analyses=len(records),
        total_damage_detected=total_damage,
        high_critical_cases=high_critical,
        average_detection_confidence=avg_conf,
        category_distribution=category_dist,
        severity_distribution=severity_dist,
        media_type_stats=media_stats,
        daily_activity=daily_activity,
        recent_activity=recent,
    )


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    search: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    media_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    """List persisted analysis history with search and multi-field filtering."""
    query = db.query(AnalysisRecord)

    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            (AnalysisRecord.original_filename.ilike(term))
            | (AnalysisRecord.analysis_code.ilike(term))
            | (AnalysisRecord.primary_category.ilike(term))
        )
    if severity and severity.upper() != "ALL":
        query = query.filter(AnalysisRecord.overall_severity == severity.upper())
    if media_type and media_type.lower() != "all":
        query = query.filter(AnalysisRecord.media_type == media_type.lower())

    rows = query.order_by(desc(AnalysisRecord.created_at)).all()

    if category and category.lower() != "all":
        filtered: List[AnalysisRecord] = []
        for row in rows:
            try:
                counts = json.loads(row.category_counts_json or "{}")
                if counts.get(category, 0) > 0 or row.primary_category == category:
                    filtered.append(row)
            except Exception:
                if row.primary_category == category:
                    filtered.append(row)
        rows = filtered

    total = len(rows)
    sliced = rows[offset : offset + limit]
    return HistoryListResponse(total=total, items=[serialize_record(r) for r in sliced])


@router.get("/history/{record_id}", response_model=AnalysisResponse)
def get_history_item(record_id: int, db: Session = Depends(get_db)) -> AnalysisResponse:
    """Retrieve a single analysis record by numeric ID."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")
    return serialize_record(record)


@router.delete("/history/{record_id}")
def delete_history_item(record_id: int, db: Session = Depends(get_db)) -> Dict[str, str]:
    """Delete an analysis record and clean up its associated media/report files."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    for path_attr in (
        record.stored_original_path,
        record.preprocessed_path,
        record.processed_path,
        record.report_path,
    ):
        if path_attr:
            try:
                Path(path_attr).unlink(missing_ok=True)
            except Exception:
                pass
    try:
        meta = json.loads(record.processing_metadata_json or "{}")
        for key in ("road_overlay_filename", "mask_overlay_filename"):
            fname = meta.get(key)
            if fname:
                (settings.processed_path / Path(fname).name).unlink(missing_ok=True)
    except Exception:
        pass

    db.delete(record)
    db.commit()
    return {"status": "deleted", "id": str(record_id)}


@router.get("/reports/{record_id}")
def download_report(
    record_id: int,
    inline: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """Serve (or regenerate) the ReportLab PDF report for an analysis record."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    report_path = Path(record.report_path) if record.report_path else (settings.reports_path / f"{record.analysis_code}.pdf")
    if not report_path.exists():
        if record.media_type != "image":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="PDF reports are generated for image analyses.",
            )
        generate_analysis_pdf(
            output_pdf_path=report_path,
            analysis_code=record.analysis_code,
            created_at=record.created_at,
            media_type=record.media_type,
            original_filename=record.original_filename,
            original_image_path=Path(record.stored_original_path),
            annotated_image_path=Path(record.processed_path),
            total_detections=record.total_detections,
            primary_category=record.primary_category,
            overall_severity=record.overall_severity,
            average_confidence=record.average_confidence,
            damaged_area_percentage=record.damaged_area_percentage,
            category_counts=json.loads(record.category_counts_json or "{}"),
            severity_counts=json.loads(record.severity_counts_json or "{}"),
            detections=json.loads(record.detections_json or "[]"),
            recommendations=json.loads(record.recommendations_json or "[]"),
            processing_metadata=json.loads(record.processing_metadata_json or "{}"),
        )
        record.report_path = str(report_path)
        db.commit()

    disposition = "inline" if inline else "attachment"
    return FileResponse(
        path=report_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'{disposition}; filename="{record.analysis_code}_report.pdf"'},
    )


@router.get("/media/{folder}/{filename}")
def serve_media(
    folder: str,
    filename: str,
    request: Request,
    download: bool = Query(default=False),
):
    """Serve stored uploaded or processed image/video files with HTTP Range streaming support."""
    folder_map = {
        "uploads": settings.upload_path,
        "processed": settings.processed_path,
    }
    base_dir = folder_map.get(folder)
    if base_dir is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Invalid media folder.")

    safe_name = Path(filename).name
    target = (base_dir / safe_name).resolve()
    if not str(target).startswith(str(base_dir.resolve())) or not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file not found.")

    mime_type, _ = mimetypes.guess_type(str(target))
    mime_type = mime_type or "application/octet-stream"

    if download:
        return FileResponse(
            path=target,
            media_type=mime_type,
            filename=safe_name,
        )

    file_size = target.stat().st_size
    range_header = request.headers.get("range")
    if range_header and range_header.startswith("bytes="):
        byte_range = range_header.replace("bytes=", "").split("-")
        start = int(byte_range[0]) if byte_range[0] else 0
        end = int(byte_range[1]) if len(byte_range) > 1 and byte_range[1] else file_size - 1
        end = min(end, file_size - 1)
        length = max(0, end - start + 1)

        def iter_range():
            with target.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        return StreamingResponse(
            iter_range(),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=mime_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
            },
        )

    return FileResponse(path=target, media_type=mime_type, headers={"Accept-Ranges": "bytes"})


@router.get("/settings", response_model=RuntimeSettingsResponse)
def get_runtime_settings() -> RuntimeSettingsResponse:
    """Return current persisted runtime inference & preprocessing settings."""
    cfg = load_runtime_settings()
    return RuntimeSettingsResponse(**cfg.__dict__)


@router.put("/settings", response_model=RuntimeSettingsResponse)
def update_runtime_settings(payload: RuntimeSettingsUpdate) -> RuntimeSettingsResponse:
    """Update and persist runtime inference & preprocessing settings."""
    updates = payload.model_dump(exclude_none=True)
    updated = save_runtime_settings(updates)
    if "model_weights_path" in updates:
        detector_service.load_model(updated.model_weights_path)
    return RuntimeSettingsResponse(**updated.__dict__)


@router.post("/model/reload", response_model=ModelStatusResponse)
def reload_model() -> ModelStatusResponse:
    """Reload YOLO model weights from the configured weights path."""
    cfg = load_runtime_settings()
    detector_service.load_model(cfg.model_weights_path)
    return ModelStatusResponse(**detector_service.get_status())


@router.get("/model/metrics")
def get_model_metrics() -> Dict:
    """Return model status and saved training evaluation metrics if available."""
    return detector_service.get_status()
