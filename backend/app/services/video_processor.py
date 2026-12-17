"""Video road damage analysis with frame sampling, multi-frame tracking, and browser-playable encoding."""

import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from app.core.settings_store import load_runtime_settings
from app.services.detector_service import CANONICAL_CATEGORIES, detector_service
from app.services.image_processor import enhance_road_frame, resize_for_inference
from app.services.severity_service import (
    SEVERITY_RANK,
    estimate_overall_severity,
    generate_recommendations,
)

try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None


# In-memory progress registry keyed by job_id
_progress_lock = Lock()
_progress_registry: Dict[str, Dict[str, Any]] = {}


def set_video_progress(job_id: Optional[str], payload: Dict[str, Any]) -> None:
    """Store progress snapshot for a video processing job."""
    if not job_id:
        return
    with _progress_lock:
        _progress_registry[job_id] = payload


def get_video_progress(job_id: str) -> Dict[str, Any]:
    """Retrieve latest progress snapshot for a video processing job."""
    with _progress_lock:
        return _progress_registry.get(
            job_id,
            {
                "job_id": job_id,
                "status": "unknown",
                "percent": 0,
                "current_frame": 0,
                "total_frames": 0,
                "sampled_frames_done": 0,
                "frame_level_detections": 0,
                "unique_observations": 0,
            },
        )


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _norm_center_dist(box_a: List[float], box_b: List[float], diag: float) -> float:
    cx1 = (box_a[0] + box_a[2]) * 0.5
    cy1 = (box_a[1] + box_a[3]) * 0.5
    cx2 = (box_b[0] + box_b[2]) * 0.5
    cy2 = (box_b[1] + box_b[3]) * 0.5
    return math.hypot(cx1 - cx2, cy1 - cy2) / max(1.0, diag)


@dataclass
class TrackedObservation:
    """Represents one unique physical road damage instance tracked across video frames."""

    track_id: int
    category: str
    raw_class: str
    last_bbox: List[float]
    best_confidence: float
    confidences: List[float] = field(default_factory=list)
    areas: List[float] = field(default_factory=list)
    worst_severity: str = "LOW"
    max_severity_score: float = 0.0
    frames_observed: int = 1
    last_seen_sample_idx: int = 0


class DamageTracker:
    """
    Lightweight IoU + spatial proximity tracker across sampled video frames.
    Prevents counting the same pothole/crack in consecutive frames as multiple physical damages.
    """

    def __init__(self, frame_w: int, frame_h: int, max_missed_samples: int = 4) -> None:
        self.diag = math.hypot(frame_w, frame_h)
        self.max_missed_samples = max_missed_samples
        self.next_id = 1
        self.tracks: List[TrackedObservation] = []

    def update(self, detections: List[Dict[str, Any]], sample_idx: int) -> List[Dict[str, Any]]:
        """Associate frame detections with active tracks and attach `track_id`."""
        active_tracks = [
            t for t in self.tracks if (sample_idx - t.last_seen_sample_idx) <= self.max_missed_samples
        ]
        matched_track_ids = set()
        annotated_dets: List[Dict[str, Any]] = []

        for det in detections:
            best_track: Optional[TrackedObservation] = None
            best_score = 0.0
            for trk in active_tracks:
                if trk.track_id in matched_track_ids:
                    continue
                if trk.category != det["category"]:
                    continue
                iou = _compute_iou(trk.last_bbox, det["bbox"])
                dist = _norm_center_dist(trk.last_bbox, det["bbox"], self.diag)
                # Camera moves along road, so allow slight center shift if IoU > 0.15 or close proximity
                if iou >= 0.15 or dist <= 0.12:
                    match_score = iou + max(0.0, 0.25 - dist)
                    if match_score > best_score:
                        best_score = match_score
                        best_track = trk

            if best_track is not None:
                matched_track_ids.add(best_track.track_id)
                best_track.last_bbox = det["bbox"]
                best_track.confidences.append(det["confidence"])
                best_track.areas.append(det["area_percentage"])
                best_track.best_confidence = max(best_track.best_confidence, det["confidence"])
                if SEVERITY_RANK.get(det["severity"], 0) > SEVERITY_RANK.get(best_track.worst_severity, 0):
                    best_track.worst_severity = det["severity"]
                best_track.max_severity_score = max(
                    best_track.max_severity_score, det["severity_score"]
                )
                best_track.frames_observed += 1
                best_track.last_seen_sample_idx = sample_idx
                assigned_id = best_track.track_id
            else:
                new_trk = TrackedObservation(
                    track_id=self.next_id,
                    category=det["category"],
                    raw_class=det["raw_class"],
                    last_bbox=det["bbox"],
                    best_confidence=det["confidence"],
                    confidences=[det["confidence"]],
                    areas=[det["area_percentage"]],
                    worst_severity=det["severity"],
                    max_severity_score=det["severity_score"],
                    frames_observed=1,
                    last_seen_sample_idx=sample_idx,
                )
                self.tracks.append(new_trk)
                matched_track_ids.add(self.next_id)
                assigned_id = self.next_id
                self.next_id += 1

            det_copy = dict(det)
            det_copy["track_id"] = assigned_id
            annotated_dets.append(det_copy)

        return annotated_dets

    def summarize_unique(self) -> List[Dict[str, Any]]:
        """Summarize deduplicated physical damage observations across the video."""
        summary: List[Dict[str, Any]] = []
        for idx, trk in enumerate(self.tracks, start=1):
            avg_conf = sum(trk.confidences) / max(1, len(trk.confidences))
            avg_area = sum(trk.areas) / max(1, len(trk.areas))
            summary.append(
                {
                    "id": idx,
                    "track_id": trk.track_id,
                    "category": trk.category,
                    "raw_class": trk.raw_class,
                    "confidence": round(avg_conf, 4),
                    "bbox": trk.last_bbox,
                    "area_percentage": round(avg_area, 2),
                    "severity": trk.worst_severity,
                    "severity_score": round(trk.max_severity_score, 3),
                    "frames_observed": trk.frames_observed,
                }
            )
        return summary


def _transcode_to_h264(raw_mp4_path: Path, final_mp4_path: Path) -> bool:
    """Transcode OpenCV mp4v output to browser-compatible H.264 MP4 via imageio-ffmpeg."""
    if imageio_ffmpeg is None:
        return False
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_mp4_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return res.returncode == 0 and final_mp4_path.exists() and final_mp4_path.stat().st_size > 0
    except Exception:
        return False


def process_video_file(
    video_path: Path,
    output_dir: Path,
    output_stem: str,
    frame_sample_rate: Optional[int] = None,
    conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    job_id: Optional[str] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Process a road video frame-by-frame using configurable frame sampling,
    track unique damage observations separately from frame-level detections,
    and save an annotated video playable in modern browsers.
    """
    detector_service.ensure_loaded()
    cfg = load_runtime_settings()
    sample_rate = max(1, int(frame_sample_rate or cfg.frame_sample_rate))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to decode uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or math.isnan(fps):
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video stream has invalid frame dimensions.")

    raw_output_path = output_dir / f"{output_stem}_raw.mp4"
    final_output_path = output_dir / f"{output_stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize OpenCV VideoWriter.")

    tracker = DamageTracker(frame_w=width, frame_h=height, max_missed_samples=4)
    frame_idx = 0
    sampled_idx = 0
    frame_level_detections = 0
    sampled_area_pcts: List[float] = []
    last_detections: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    def report(status: str, pct: int) -> None:
        payload = {
            "job_id": job_id,
            "status": status,
            "percent": pct,
            "current_frame": frame_idx,
            "total_frames": max(total_frames, frame_idx),
            "sampled_frames_done": sampled_idx,
            "frame_level_detections": frame_level_detections,
            "unique_observations": len(tracker.tracks),
        }
        set_video_progress(job_id, payload)
        if progress_callback:
            progress_callback(payload)

    report("processing", 2)

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                resized, sx, sy = resize_for_inference(frame_bgr, cfg.max_inference_dim)
                enhanced, _ = enhance_road_frame(
                    resized,
                    enable_denoise=cfg.enable_denoise,
                    enable_clahe=cfg.enable_clahe,
                )
                run_res = detector_service.detect_image(
                    original_bgr=frame_bgr,
                    inference_bgr=enhanced,
                    scale_x=sx,
                    scale_y=sy,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    runtime_cfg=cfg,
                    full_road_analysis=False,
                )
                frame_level_detections += len(run_res.detections)
                sampled_area_pcts.append(run_res.damaged_area_percentage)
                last_detections = tracker.update(run_res.detections, sampled_idx)
                sampled_idx += 1

            annotated_frame = detector_service.draw_detections(
                frame_bgr, last_detections, upscale_small=False
            )
            # Subtle HUD bar on video frame
            hud_text = (
                f"Frame {frame_idx + 1} | Sampled: {sampled_idx} (1/{sample_rate}) | "
                f"Unique Observations: {len(tracker.tracks)} | Frame Detections: {frame_level_detections}"
            )
            cv2.rectangle(annotated_frame, (0, 0), (width, 30), (15, 23, 42), -1)
            cv2.putText(
                annotated_frame,
                hud_text,
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (56, 189, 248),
                1,
                cv2.LINE_AA,
            )
            writer.write(annotated_frame)

            frame_idx += 1
            if total_frames > 0 and frame_idx % max(1, sample_rate * 2) == 0:
                pct = min(92, max(5, int((frame_idx / total_frames) * 90)))
                report("processing", pct)
    finally:
        cap.release()
        writer.release()

    report("encoding", 95)
    if _transcode_to_h264(raw_output_path, final_output_path):
        raw_output_path.unlink(missing_ok=True)
        encoding_codec = "h264"
    else:
        raw_output_path.replace(final_output_path)
        encoding_codec = "mp4v"

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    unique_detections = tracker.summarize_unique()

    category_counts: Dict[str, int] = {cat: 0 for cat in CANONICAL_CATEGORIES}
    severity_counts: Dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for item in unique_detections:
        cat = item["category"]
        sev = item["severity"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    avg_conf = (
        round(sum(d["confidence"] for d in unique_detections) / len(unique_detections), 4)
        if unique_detections
        else 0.0
    )
    avg_damaged_area = (
        round(sum(sampled_area_pcts) / len(sampled_area_pcts), 2)
        if sampled_area_pcts
        else 0.0
    )
    overall_sev = estimate_overall_severity(unique_detections, avg_damaged_area, cfg)
    nonzero_cats = [(k, v) for k, v in category_counts.items() if v > 0]
    primary_cat = max(nonzero_cats, key=lambda kv: kv[1])[0] if nonzero_cats else "None"
    recommendations = generate_recommendations(category_counts, overall_sev, unique_detections)

    report("completed", 100)

    return {
        "processed_filename": final_output_path.name,
        "processed_path": final_output_path,
        "total_detections": len(unique_detections),
        "unique_damage_observations": len(unique_detections),
        "frame_level_detections": frame_level_detections,
        "primary_category": primary_cat,
        "overall_severity": overall_sev,
        "average_confidence": avg_conf,
        "damaged_area_percentage": avg_damaged_area,
        "category_counts": category_counts,
        "severity_counts": severity_counts,
        "detections": unique_detections,
        "recommendations": recommendations,
        "processing_metadata": {
            "fps": round(float(fps), 2),
            "width": width,
            "height": height,
            "total_frames": frame_idx,
            "sampled_frames": sampled_idx,
            "frame_sample_rate": sample_rate,
            "duration_seconds": round(frame_idx / max(1.0, float(fps)), 2),
            "processing_time_seconds": elapsed_sec,
            "video_codec": encoding_codec,
        },
    }
