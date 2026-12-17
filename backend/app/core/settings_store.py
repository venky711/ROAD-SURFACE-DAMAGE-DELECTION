"""Persistent runtime configuration store editable from the Settings UI."""

import json
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any, Dict

from app.core.config import BACKEND_ROOT, settings


RUNTIME_SETTINGS_FILE = BACKEND_ROOT / "runtime_settings.json"
_lock = Lock()


@dataclass
class RuntimeSettings:
    """Mutable runtime inference, tiling, road masking, and preprocessing settings."""

    confidence_threshold: float = settings.CONFIDENCE_THRESHOLD
    iou_threshold: float = settings.IOU_THRESHOLD
    max_inference_dim: int = settings.MAX_INFERENCE_DIM
    tile_size: int = settings.TILE_SIZE
    tile_overlap: float = settings.TILE_OVERLAP
    max_detections: int = settings.MAX_DETECTIONS
    inference_device: str = settings.INFERENCE_DEVICE
    enable_tiled_inference: bool = settings.ENABLE_TILED_INFERENCE
    enable_road_masking: bool = settings.ENABLE_ROAD_MASKING
    enable_cv_hybrid: bool = settings.ENABLE_CV_HYBRID
    enable_denoise: bool = settings.ENABLE_DENOISE
    enable_clahe: bool = settings.ENABLE_CLAHE
    frame_sample_rate: int = settings.DEFAULT_FRAME_SAMPLE_RATE
    model_weights_path: str = settings.MODEL_WEIGHTS_PATH
    severity_low_max: float = 0.28
    severity_medium_max: float = 0.52
    severity_high_max: float = 0.76


def load_runtime_settings() -> RuntimeSettings:
    """Load persisted runtime settings or fall back to environment defaults."""
    with _lock:
        if not RUNTIME_SETTINGS_FILE.exists():
            return RuntimeSettings()
        try:
            data = json.loads(RUNTIME_SETTINGS_FILE.read_text(encoding="utf-8"))
            defaults = asdict(RuntimeSettings())
            defaults.update({k: v for k, v in data.items() if k in defaults})
            return RuntimeSettings(**defaults)
        except Exception:
            return RuntimeSettings()


def save_runtime_settings(updates: Dict[str, Any]) -> RuntimeSettings:
    """Validate, merge, and persist runtime settings to disk."""
    current = asdict(load_runtime_settings())
    for key, val in updates.items():
        if key in current and val is not None:
            current[key] = val

    # Clamp numeric values to safe operational ranges
    current["confidence_threshold"] = max(0.05, min(0.95, float(current["confidence_threshold"])))
    current["iou_threshold"] = max(0.10, min(0.95, float(current["iou_threshold"])))
    current["max_inference_dim"] = max(320, min(3840, int(current["max_inference_dim"])))
    current["tile_size"] = max(320, min(1280, int(current["tile_size"])))
    current["tile_overlap"] = max(0.0, min(0.60, float(current["tile_overlap"])))
    current["max_detections"] = max(5, min(300, int(current["max_detections"])))
    device_val = str(current.get("inference_device", "auto")).strip().lower()
    if device_val not in {"auto", "cpu", "cuda", "cuda:0", "0"}:
        device_val = "auto"
    current["inference_device"] = device_val
    current["enable_tiled_inference"] = bool(current["enable_tiled_inference"])
    current["enable_road_masking"] = bool(current["enable_road_masking"])
    current["enable_cv_hybrid"] = bool(current["enable_cv_hybrid"])
    current["frame_sample_rate"] = max(1, min(60, int(current["frame_sample_rate"])))
    current["enable_denoise"] = bool(current["enable_denoise"])
    current["enable_clahe"] = bool(current["enable_clahe"])
    current["severity_low_max"] = max(0.05, min(0.60, float(current["severity_low_max"])))
    current["severity_medium_max"] = max(
        current["severity_low_max"] + 0.05, min(0.80, float(current["severity_medium_max"]))
    )
    current["severity_high_max"] = max(
        current["severity_medium_max"] + 0.05, min(0.98, float(current["severity_high_max"]))
    )

    updated = RuntimeSettings(**current)
    with _lock:
        RUNTIME_SETTINGS_FILE.write_text(
            json.dumps(asdict(updated), indent=2),
            encoding="utf-8",
        )
    return updated
