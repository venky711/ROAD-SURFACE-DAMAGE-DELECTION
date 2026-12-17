"""End-to-end live YOLO inference, video tracking, DB history, and PDF tests."""

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _make_road_image(path: Path) -> Path:
    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    # Textured asphalt grain + dark pothole + longitudinal crack
    rng = np.random.default_rng(7)
    noise = rng.integers(-12, 13, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.ellipse(img, (320, 280), (65, 38), 10, 0, 360, (25, 25, 25), -1)
    cv2.line(img, (180, 80), (200, 440), (32, 32, 32), 4)
    cv2.imwrite(str(path), img)
    return path


def _make_road_video(path: Path) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (480, 320))
    for i in range(12):
        frame = np.full((320, 480, 3), 95, dtype=np.uint8)
        cv2.ellipse(frame, (240, 180 + i * 2), (45, 26), 0, 0, 360, (28, 28, 28), -1)
        writer.write(frame)
    writer.release()
    return path


def test_live_model_loaded():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"]["model_loaded"] is True
    assert len(body["model"]["raw_classes"]) == 4


def test_live_image_analysis_history_pdf_and_cleanup(tmp_path):
    img_path = _make_road_image(tmp_path / "test_road.jpg")
    with img_path.open("rb") as f:
        resp = client.post(
            "/api/analyze/image",
            data={"confidence_threshold": "0.25", "iou_threshold": "0.45"},
            files={"file": ("test_road.jpg", f, "image/jpeg")},
        )
    assert resp.status_code == 200, resp.text
    record = resp.json()
    record_id = record["id"]

    assert record["media_type"] == "image"
    assert record["original_url"].startswith("/api/media/uploads/")
    assert record["processed_url"].startswith("/api/media/processed/")
    assert record["report_url"] == f"/api/reports/{record_id}"

    # Verify media & PDF download endpoints
    proc_resp = client.get(record["processed_url"])
    assert proc_resp.status_code == 200
    assert len(proc_resp.content) > 1000

    pdf_resp = client.get(record["report_url"])
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content[:4] == b"%PDF"

    # Verify history lookup & search
    hist_resp = client.get(f"/api/history?search={record['analysis_code']}")
    assert hist_resp.status_code == 200
    assert hist_resp.json()["total"] >= 1

    single_resp = client.get(f"/api/history/{record_id}")
    assert single_resp.status_code == 200
    assert single_resp.json()["analysis_code"] == record["analysis_code"]

    # Verify dashboard stats reflect record
    stats_resp = client.get("/api/dashboard/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["total_images_analysed"] >= 1

    # Clean up test record
    del_resp = client.delete(f"/api/history/{record_id}")
    assert del_resp.status_code == 200


def test_high_res_tiled_road_analysis_and_cleanup(tmp_path):
    # 1600x900 scene: sky + trees + wide asphalt road with cracks & potholes
    scene = np.zeros((900, 1600, 3), dtype=np.uint8)
    scene[:220, :] = (235, 195, 130)      # Sky
    scene[220:320, :] = (40, 160, 50)     # Trees
    scene[320:, :] = (88, 88, 88)         # Asphalt
    cv2.ellipse(scene, (500, 620), (85, 52), 5, 0, 360, (25, 25, 25), -1)
    cv2.line(scene, (1050, 390), (1120, 860), (22, 22, 22), 5)
    img_path = tmp_path / "highres_road.jpg"
    cv2.imwrite(str(img_path), scene)

    with img_path.open("rb") as f:
        resp = client.post(
            "/api/analyze/image",
            files={"file": ("highres_road.jpg", f, "image/jpeg")},
        )
    assert resp.status_code == 200, resp.text
    rec = resp.json()
    meta = rec["processing_metadata"]
    assert meta["tiles_processed"] >= 1
    assert rec["road_overlay_url"] is not None
    assert rec["mask_overlay_url"] is not None
    assert client.get(rec["road_overlay_url"]).status_code == 200
    assert client.get(rec["mask_overlay_url"]).status_code == 200
    assert meta["road_surface_pixels"] < 1600 * 900

    assert client.delete(f"/api/history/{rec['id']}").status_code == 200
    assert client.get(f"/api/history/{record_id}").status_code == 404


def test_live_video_analysis_and_cleanup(tmp_path):
    vid_path = _make_road_video(tmp_path / "test_survey.mp4")
    job_id = "pytest_vid_job_1"
    with vid_path.open("rb") as f:
        resp = client.post(
            "/api/analyze/video",
            data={"frame_sample_rate": "3", "job_id": job_id},
            files={"file": ("test_survey.mp4", f, "video/mp4")},
        )
    assert resp.status_code == 200, resp.text
    record = resp.json()
    record_id = record["id"]

    assert record["media_type"] == "video"
    assert record["processing_metadata"]["total_frames"] == 12
    assert record["processing_metadata"]["sampled_frames"] == 4
    assert record["processing_metadata"]["video_codec"] in {"h264", "mp4v"}

    # Verify progress endpoint recorded completion
    prog_resp = client.get(f"/api/analyze/video/progress/{job_id}")
    assert prog_resp.status_code == 200
    assert prog_resp.json()["status"] == "completed"
    assert prog_resp.json()["percent"] == 100

    # Verify Range streaming on processed video
    stream_resp = client.get(record["processed_url"], headers={"Range": "bytes=0-1023"})
    assert stream_resp.status_code == 206
    assert len(stream_resp.content) > 0

    # Clean up test record
    del_resp = client.delete(f"/api/history/{record_id}")
    assert del_resp.status_code == 200


def test_high_res_tiled_road_analysis_and_cleanup(tmp_path):
    # 1600x900 scene: sky + trees + wide asphalt road with cracks & potholes
    scene = np.zeros((900, 1600, 3), dtype=np.uint8)
    scene[:220, :] = (235, 195, 130)      # Sky
    scene[220:320, :] = (40, 160, 50)     # Trees
    scene[320:, :] = (88, 88, 88)         # Asphalt
    cv2.ellipse(scene, (500, 620), (85, 52), 5, 0, 360, (25, 25, 25), -1)
    cv2.line(scene, (1050, 390), (1120, 860), (22, 22, 22), 5)
    img_path = tmp_path / "highres_road.jpg"
    cv2.imwrite(str(img_path), scene)

    with img_path.open("rb") as f:
        resp = client.post(
            "/api/analyze/image",
            files={"file": ("highres_road.jpg", f, "image/jpeg")},
        )
    assert resp.status_code == 200, resp.text
    rec = resp.json()
    meta = rec["processing_metadata"]
    assert meta["tiles_processed"] >= 1
    assert rec["road_overlay_url"] is not None
    assert rec["mask_overlay_url"] is not None
    assert client.get(rec["road_overlay_url"]).status_code == 200
    assert client.get(rec["mask_overlay_url"]).status_code == 200
    assert meta["road_surface_pixels"] < 1600 * 900

    assert client.delete(f"/api/history/{rec['id']}").status_code == 200
