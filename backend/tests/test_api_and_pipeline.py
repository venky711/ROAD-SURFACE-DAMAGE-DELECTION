"""Automated tests for FastAPI endpoints, OpenCV pipeline, tracker, and PDF generator."""

import io
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.core.settings_store import RuntimeSettings
from app.main import app
from app.services.image_processor import preprocess_image_file
from app.services.report_service import generate_analysis_pdf
from app.services.severity_service import (
    estimate_detection_severity,
    estimate_overall_severity,
    generate_recommendations,
)
from app.services.video_processor import DamageTracker


client = TestClient(app)


def _create_dummy_road_jpg(path: Path) -> Path:
    img = np.full((360, 640, 3), 85, dtype=np.uint8)
    cv2.line(img, (120, 40), (160, 320), (30, 30, 30), 4)
    cv2.circle(img, (420, 220), 45, (40, 40, 40), -1)
    cv2.imwrite(str(path), img)
    return path


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["database_connected"] is True
    assert data["ultralytics_available"] is True
    assert "opencv_version" in data


def test_invalid_image_extension_rejected():
    resp = client.post(
        "/api/analyze/image",
        files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400
    assert "Unsupported image format" in resp.json()["detail"]


def test_invalid_video_extension_rejected():
    resp = client.post(
        "/api/analyze/video",
        files={"file": ("clip.mkv", b"dummy", "video/x-matroska")},
    )
    assert resp.status_code == 400
    assert "Unsupported video format" in resp.json()["detail"]


def test_settings_roundtrip():
    orig = client.get("/api/settings").json()
    updated = client.put(
        "/api/settings",
        json={"confidence_threshold": 0.35, "frame_sample_rate": 6},
    )
    assert updated.status_code == 200
    assert updated.json()["confidence_threshold"] == 0.35
    assert updated.json()["frame_sample_rate"] == 6

    # Restore original settings
    client.put("/api/settings", json=orig)


def test_opencv_preprocessing_pipeline(tmp_path):
    img_path = _create_dummy_road_jpg(tmp_path / "road.jpg")
    res = preprocess_image_file(img_path, max_inference_dim=400, enable_denoise=True, enable_clahe=True)
    assert res.original_bgr.shape == (360, 640, 3)
    assert max(res.enhanced_bgr.shape[:2]) >= 400
    assert res.quality_metrics["denoised"] is True
    assert res.quality_metrics["clahe_applied"] is True


def test_severity_and_recommendations():
    cfg = RuntimeSettings()
    sev, score = estimate_detection_severity(
        category="Pothole",
        confidence=0.88,
        area_percentage=14.5,
        bbox_aspect_ratio=1.2,
        cfg=cfg,
    )
    assert sev in {"HIGH", "CRITICAL"}
    assert 0.5 <= score <= 1.0

    dets = [{"category": "Pothole", "severity": sev}]
    overall = estimate_overall_severity(dets, 14.5, cfg)
    assert overall in {"HIGH", "CRITICAL"}

    recs = generate_recommendations({"Pothole": 1}, overall, dets)
    assert len(recs) >= 1
    assert any("Pothole" in r["title"] for r in recs)


def test_video_damage_tracker_deduplication():
    tracker = DamageTracker(frame_w=640, frame_h=360, max_missed_samples=3)
    det_frame0 = [
        {
            "id": 1,
            "category": "Pothole",
            "raw_class": "D40",
            "confidence": 0.82,
            "bbox": [100.0, 120.0, 200.0, 200.0],
            "area_percentage": 3.5,
            "severity": "MEDIUM",
            "severity_score": 0.45,
        }
    ]
    det_frame1 = [
        {
            "id": 1,
            "category": "Pothole",
            "raw_class": "D40",
            "confidence": 0.87,
            "bbox": [106.0, 124.0, 206.0, 204.0],
            "area_percentage": 3.6,
            "severity": "MEDIUM",
            "severity_score": 0.46,
        }
    ]
    t0 = tracker.update(det_frame0, sample_idx=0)
    t1 = tracker.update(det_frame1, sample_idx=1)
    assert t0[0]["track_id"] == t1[0]["track_id"]
    unique = tracker.summarize_unique()
    assert len(unique) == 1
    assert unique[0]["frames_observed"] == 2


def test_pdf_report_generation(tmp_path):
    orig_img = _create_dummy_road_jpg(tmp_path / "orig.jpg")
    ann_img = _create_dummy_road_jpg(tmp_path / "ann.jpg")
    out_pdf = tmp_path / "report.pdf"

    generate_analysis_pdf(
        output_pdf_path=out_pdf,
        analysis_code="IMG-TEST-001",
        created_at=datetime.now(timezone.utc),
        media_type="image",
        original_filename="road_sample.jpg",
        original_image_path=orig_img,
        annotated_image_path=ann_img,
        total_detections=1,
        primary_category="Pothole",
        overall_severity="HIGH",
        average_confidence=0.89,
        damaged_area_percentage=5.2,
        category_counts={"Pothole": 1, "Longitudinal crack": 0, "Transverse crack": 0, "Alligator crack": 0, "Other surface damage": 0},
        severity_counts={"LOW": 0, "MEDIUM": 0, "HIGH": 1, "CRITICAL": 0},
        detections=[
            {
                "id": 1,
                "category": "Pothole",
                "raw_class": "D40",
                "confidence": 0.89,
                "area_percentage": 5.2,
                "severity": "HIGH",
            }
        ],
        recommendations=[
            {
                "category": "Pothole",
                "severity": "HIGH",
                "title": "Pothole Inspection & Maintenance Review (1 detected)",
                "action": "Recommend field inspection and localized repair.",
                "priority": "High",
            }
        ],
        processing_metadata={"original_width": 640, "original_height": 360, "inference_time_ms": 42.5, "clahe_applied": True},
    )
    assert out_pdf.exists()
    assert out_pdf.stat().st_size > 2000
    assert out_pdf.read_bytes()[:4] == b"%PDF"


def test_dashboard_and_history_endpoints():
    dash = client.get("/api/dashboard/stats")
    assert dash.status_code == 200
    assert "total_images_analysed" in dash.json()

    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert "items" in hist.json()


def test_unconfigured_model_returns_honest_503(tmp_path):
    weights_file = Path("backend/weights/road_damage_yolov8.pt")
    if weights_file.exists():
        return  # Skip unconfigured check when weights are installed
    img_path = _create_dummy_road_jpg(tmp_path / "sample.jpg")
    with img_path.open("rb") as f:
        resp = client.post(
            "/api/analyze/image",
            files={"file": ("sample.jpg", f, "image/jpeg")},
        )
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == "MODEL_NOT_CONFIGURED"


def test_road_surface_segmentation_excludes_sky_and_trees():
    from app.services.road_surface_segmenter import segment_road_surface

    # Top: bright sky & vivid green foliage; Bottom: gray asphalt road
    scene = np.zeros((320, 480, 3), dtype=np.uint8)
    scene[:90, :] = (235, 190, 120)        # Sky blue
    scene[90:140, :] = (40, 165, 50)       # Green trees
    scene[140:, :] = (90, 90, 90)          # Gray asphalt
    res = segment_road_surface(scene)
    assert not res.fallback_full_frame
    assert 35.0 <= res.road_coverage_pct <= 70.0
    # Top sky region must be excluded
    assert int(np.count_nonzero(res.mask[:80, :])) == 0
    # Bottom road region must be included
    assert np.mean(res.mask[160:, :] > 0) > 0.85


def test_crack_analyzer_rejects_white_paint_detects_dark_crack():
    from app.services.crack_analyzer import analyze_cracks

    road = np.full((480, 640, 3), 105, dtype=np.uint8)
    mask = np.full((480, 640), 255, dtype=np.uint8)
    # Bright white lane marking (should NOT be detected as crack)
    cv2.rectangle(road, (80, 60), (105, 420), (240, 240, 240), -1)
    # Dark jagged crack on right side (SHOULD be detected)
    pts = np.array([[420, 70], [435, 160], [418, 250], [442, 340], [430, 430]], dtype=np.int32)
    cv2.polylines(road, [pts], False, (25, 25, 25), 4)

    res = analyze_cracks(road, mask, min_confidence=0.25)
    assert len(res.detections) >= 1
    # Ensure no detection centered on the white lane stripe (x in [70..115])
    assert not any(d["bbox"][0] >= 65 and d["bbox"][2] <= 125 for d in res.detections)


def test_tiling_and_duplicate_merging():
    from app.services.detector_service import _generate_tiles, _merge_detections

    tiles = _generate_tiles(1600, 900, tile_size=640, overlap=0.25)
    assert len(tiles) >= 6
    dups = [
        {"category": "Pothole", "confidence": 0.82, "bbox": [100.0, 100.0, 220.0, 210.0], "source": "yolo"},
        {"category": "Pothole", "confidence": 0.65, "bbox": [104.0, 105.0, 218.0, 208.0], "source": "yolo"},
        {"category": "Longitudinal crack", "confidence": 0.55, "bbox": [400.0, 80.0, 430.0, 320.0], "source": "opencv_cv"},
    ]
    merged = _merge_detections(dups, iou_threshold=0.45, max_detections=50)
    assert len(merged) == 2
    assert merged[0]["confidence"] == 0.82
