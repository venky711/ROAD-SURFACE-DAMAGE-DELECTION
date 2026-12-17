"""YOLO + OpenCV hybrid road surface damage detection service with tiled inference and road masking."""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import BACKEND_ROOT, settings
from app.core.settings_store import RuntimeSettings, load_runtime_settings
from app.services.crack_analyzer import analyze_cracks
from app.services.image_processor import enhance_road_frame, resize_for_inference
from app.services.pothole_analyzer import analyze_potholes_and_deterioration
from app.services.road_surface_segmenter import RoadMaskResult, segment_road_surface
from app.services.severity_service import (
    estimate_detection_severity,
    estimate_overall_severity,
    generate_recommendations,
)

# Keep Ultralytics config portable inside the workspace to avoid AppData permission issues
_yolo_cfg_dir = BACKEND_ROOT / ".ultralytics"
_yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_yolo_cfg_dir))

ULTRALYTICS_IMPORT_ERROR: Optional[str] = None
try:
    import torch
    from ultralytics import YOLO

    ULTRALYTICS_AVAILABLE = True
except Exception as _imp_exc:
    torch = None
    YOLO = None
    ULTRALYTICS_AVAILABLE = False
    ULTRALYTICS_IMPORT_ERROR = str(_imp_exc)


CANONICAL_CATEGORIES = [
    "Pothole",
    "Longitudinal crack",
    "Transverse crack",
    "Alligator crack",
    "Surface deterioration",
]

# Required color coding (BGR): Potholes=Red, Cracks=Yellow, Surface deterioration=Orange
CATEGORY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Pothole": (48, 48, 239),                # Red
    "Longitudinal crack": (0, 220, 255),     # Yellow
    "Transverse crack": (30, 200, 255),      # Warm Yellow
    "Alligator crack": (0, 178, 255),        # Gold Yellow
    "Surface deterioration": (22, 115, 249), # Orange
    "Other surface damage": (22, 115, 249),  # Orange (legacy alias)
}

SEVERITY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "LOW": (129, 185, 16),       # Emerald
    "MEDIUM": (11, 158, 245),    # Amber
    "HIGH": (22, 115, 249),      # Orange
    "CRITICAL": (48, 48, 239),   # Red
}


class ModelNotConfiguredError(RuntimeError):
    """Raised when YOLO road damage weights are missing or invalid."""


@dataclass
class DetectionRunResult:
    """Structured inference result on a single BGR frame or full road image."""

    annotated_bgr: np.ndarray
    detections: List[Dict[str, Any]]
    category_counts: Dict[str, int]
    severity_counts: Dict[str, int]
    average_confidence: float
    damaged_area_percentage: float
    overall_severity: str
    primary_category: str
    recommendations: List[Dict[str, str]]
    inference_time_ms: float
    road_overlay_bgr: Optional[np.ndarray] = None
    mask_overlay_bgr: Optional[np.ndarray] = None
    area_metrics: Dict[str, Any] = field(default_factory=dict)


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _box_ios(a: List[float], b: List[float]) -> float:
    """Intersection over Smaller box area (detects partial boxes nested inside fuller detections)."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _is_crack_category(cat: str) -> bool:
    return "crack" in cat.lower()


def _generate_tiles(
    img_w: int, img_h: int, tile_size: int, overlap: float
) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping (x1, y1, x2, y2) tiles covering the entire image."""
    tw = min(img_w, tile_size)
    th = min(img_h, tile_size)
    step_x = max(64, int(round(tw * (1.0 - overlap))))
    step_y = max(64, int(round(th * (1.0 - overlap))))

    xs = list(range(0, max(1, img_w - tw + 1), step_x))
    if not xs or xs[-1] + tw < img_w:
        xs.append(max(0, img_w - tw))

    ys = list(range(0, max(1, img_h - th + 1), step_y))
    if not ys or ys[-1] + th < img_h:
        ys.append(max(0, img_h - th))

    tiles: List[Tuple[int, int, int, int]] = []
    for y1 in ys:
        for x1 in xs:
            tiles.append((x1, y1, min(img_w, x1 + tw), min(img_h, y1 + th)))
    return tiles


def _merge_detections(
    candidates: List[Dict[str, Any]],
    iou_threshold: float,
    max_detections: int,
) -> List[Dict[str, Any]]:
    """Merge duplicate detections from overlapping tiles and multi-scale passes."""
    if not candidates:
        return []

    # Sort highest confidence first, prioritizing trained YOLO detections slightly on ties
    ordered = sorted(
        candidates,
        key=lambda d: (d["confidence"], 1 if d.get("source") == "yolo" else 0),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []

    for cand in ordered:
        duplicate = False
        for existing in kept:
            same_cat = existing["category"] == cand["category"]
            both_cracks = _is_crack_category(existing["category"]) and _is_crack_category(cand["category"])
            both_cv = existing.get("source") == "opencv_cv" and cand.get("source") == "opencv_cv"

            iou = _box_iou(existing["bbox"], cand["bbox"])
            ios = _box_ios(existing["bbox"], cand["bbox"])
            if same_cat or both_cracks:
                if iou >= iou_threshold or (same_cat and ios >= 0.65) or (both_cracks and ios >= 0.72):
                    duplicate = True
                    break
            elif both_cv and (iou >= 0.65 or ios >= 0.78):
                # Avoid emitting both an OpenCV Pothole and OpenCV Crack on the exact same region
                duplicate = True
                break

        if not duplicate:
            kept.append(cand)
            if len(kept) >= max_detections:
                break

    return kept


class RoadDamageDetector:
    """Manages YOLO road damage model loading, tiled inference, CV hybrid analysis, and visualization."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._model: Any = None
        self._loaded_weights_path: Optional[str] = None
        self._raw_classes: Dict[int, str] = {}
        self._class_mapping: Dict[str, str] = {}
        self._canonical_classes: List[str] = list(CANONICAL_CATEGORIES)
        self._device: str = "cpu"
        self._model_task: str = "detect"
        self._model_input_size: int = 640
        self._model_params: int = 0
        self._training_dataset: str = "Unknown"
        self._status_message: str = "Model weights not loaded yet."
        self._load_class_mapping()

    def _load_class_mapping(self) -> None:
        mapping_path = settings.resolve_path(settings.CLASS_MAPPING_PATH)
        if mapping_path.exists():
            try:
                payload = json.loads(mapping_path.read_text(encoding="utf-8"))
                self._canonical_classes = payload.get("canonical_classes", list(CANONICAL_CATEGORIES))
                raw_map = payload.get("mappings", {})
                self._class_mapping = {str(k).strip().lower(): str(v) for k, v in raw_map.items()}
                return
            except Exception:
                pass
        self._class_mapping = {
            "d00": "Longitudinal crack",
            "d10": "Transverse crack",
            "d20": "Alligator crack",
            "d40": "Pothole",
            "pothole": "Pothole",
            "potholes": "Pothole",
            "longitudinal crack": "Longitudinal crack",
            "longitudinal_crack": "Longitudinal crack",
            "transverse crack": "Transverse crack",
            "transverse_crack": "Transverse crack",
            "alligator crack": "Alligator crack",
            "alligator_crack": "Alligator crack",
        }

    def _resolve_device(self, requested: Optional[str] = None) -> str:
        req = (requested or "auto").strip().lower()
        cuda_ok = torch is not None and torch.cuda.is_available()
        if req == "cpu":
            return "cpu"
        if req in {"cuda", "cuda:0", "0"}:
            return "cuda:0" if cuda_ok else "cpu"
        return "cuda:0" if cuda_ok else "cpu"

    def load_model(self, weights_path_override: Optional[str] = None) -> bool:
        """Load YOLO weights if available and verify road-damage class compatibility."""
        with self._lock:
            self._load_class_mapping()
            cfg = load_runtime_settings()
            configured_path = weights_path_override or cfg.model_weights_path
            resolved = settings.resolve_path(configured_path)
            self._device = self._resolve_device(cfg.inference_device)

            if not ULTRALYTICS_AVAILABLE:
                self._model = None
                self._loaded_weights_path = None
                self._raw_classes = {}
                err_suffix = f" ({ULTRALYTICS_IMPORT_ERROR})" if ULTRALYTICS_IMPORT_ERROR else ""
                self._status_message = (
                    f"Ultralytics / PyTorch packages could not be loaded{err_suffix}."
                )
                return False

            if not resolved.exists() or not resolved.is_file():
                self._model = None
                self._loaded_weights_path = None
                self._raw_classes = {}
                self._status_message = (
                    f"Road damage YOLO weights not found at '{resolved}'. "
                    "Place trained RDD2022/road-damage '.pt' weights at that path or run "
                    "training/download_pretrained.py / training/train.py."
                )
                return False

            try:
                model = YOLO(str(resolved))
                names = getattr(model, "names", {}) or {}
                if isinstance(names, list):
                    names = {idx: str(name) for idx, name in enumerate(names)}
                else:
                    names = {int(k): str(v) for k, v in names.items()}

                mapped_hits = sum(
                    1 for n in names.values() if n.strip().lower() in self._class_mapping
                )
                if len(names) >= 50 and mapped_hits == 0:
                    self._model = None
                    self._loaded_weights_path = None
                    self._raw_classes = names
                    self._status_message = (
                        f"Weights at '{resolved}' appear to be a generic object model "
                        f"({len(names)} classes) with no mapped road damage classes. "
                        "Provide road-damage trained weights (e.g., RDD2022) instead."
                    )
                    return False

                model_args = getattr(getattr(model, "model", None), "args", {}) or {}
                self._model = model
                self._loaded_weights_path = str(resolved)
                self._raw_classes = names
                self._model_task = str(getattr(model, "task", "detect"))
                self._model_input_size = int(model_args.get("imgsz", 640)) if isinstance(model_args, dict) else 640
                self._training_dataset = str(model_args.get("data", "Custom Road Dataset")) if isinstance(model_args, dict) else "Custom Road Dataset"
                try:
                    self._model_params = sum(p.numel() for p in model.model.parameters())
                except Exception:
                    self._model_params = 0

                self._status_message = (
                    f"Loaded {self._model_task} model '{resolved.name}' on {self._device} "
                    f"(imgsz={self._model_input_size}, classes: {', '.join(names.values())})"
                )
                return True
            except Exception as exc:
                self._model = None
                self._loaded_weights_path = None
                self._raw_classes = {}
                self._status_message = f"Failed to load YOLO weights '{resolved}': {exc}"
                return False

    def ensure_loaded(self) -> None:
        """Ensure model is loaded or raise ModelNotConfiguredError."""
        cfg = load_runtime_settings()
        target = str(settings.resolve_path(cfg.model_weights_path))
        if self._model is None or self._loaded_weights_path != target:
            self.load_model(cfg.model_weights_path)
        if self._model is None:
            raise ModelNotConfiguredError(self._status_message)

    def get_metrics(self) -> Optional[Dict[str, Any]]:
        """Read saved evaluation metrics (`weights/metrics.json`) if present."""
        metrics_path = settings.resolve_path(settings.MODEL_METRICS_PATH)
        if not metrics_path.exists():
            return None
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def get_status(self) -> Dict[str, Any]:
        """Return model readiness, architecture details, supported classes, and evaluation metrics."""
        cfg = load_runtime_settings()
        resolved = settings.resolve_path(cfg.model_weights_path)
        if self._model is None and resolved.exists():
            self.load_model(cfg.model_weights_path)
        self._device = self._resolve_device(cfg.inference_device)
        return {
            "model_configured": resolved.exists() and self._model is not None,
            "model_loaded": self._model is not None,
            "weights_path": str(resolved),
            "weights_exists": resolved.exists(),
            "device": self._device,
            "model_task": self._model_task,
            "model_input_size": self._model_input_size,
            "model_params": self._model_params,
            "training_dataset": self._training_dataset,
            "raw_classes": self._raw_classes,
            "canonical_classes": self._canonical_classes,
            "status_message": self._status_message,
            "metrics": self.get_metrics(),
        }

    def map_class(self, raw_class: str) -> str:
        """Map raw model label (e.g., D40) to canonical human-readable category."""
        key = raw_class.strip().lower()
        if key in self._class_mapping:
            return self._class_mapping[key]
        if "pothole" in key:
            return "Pothole"
        if "alligator" in key or "crocodile" in key:
            return "Alligator crack"
        if "longitudinal" in key:
            return "Longitudinal crack"
        if "transverse" in key:
            return "Transverse crack"
        return "Surface deterioration"

    @staticmethod
    def draw_detections(
        bgr_img: np.ndarray,
        detections: List[Dict[str, Any]],
        label_suffix: str = "",
        damage_mask_layers: Optional[Dict[str, np.ndarray]] = None,
        upscale_small: bool = True,
    ) -> np.ndarray:
        """
        Draw color-coded bounding boxes (Pothole=Red, Cracks=Yellow, Deterioration=Orange),
        optional pixel segmentation masks, and collision-free non-overlapping text labels.
        """
        canvas = bgr_img.copy()
        orig_h, orig_w = canvas.shape[:2]

        # 1. Blend pixel-level damage masks at native resolution first
        if damage_mask_layers:
            mask_tint = np.zeros_like(canvas)
            has_any = False
            layer_colors = {
                "pothole": (48, 48, 239),          # Red
                "crack": (0, 220, 255),            # Yellow
                "deterioration": (22, 115, 249),   # Orange
            }
            for key, color in layer_colors.items():
                m = damage_mask_layers.get(key)
                if m is not None and np.any(m > 0):
                    mask_tint[m > 0] = color
                    has_any = True
            if has_any:
                active = np.any(mask_tint > 0, axis=2)
                canvas[active] = cv2.addWeighted(
                    canvas[active], 0.62, mask_tint[active], 0.38, 0
                )

        # Upscale tiny images (e.g. 227x148 thumbnails) to >=720px for crisp, non-overlapping labels
        disp_scale = 1.0
        if upscale_small and max(orig_w, orig_h) < 720:
            disp_scale = 720.0 / float(max(orig_w, orig_h))
            canvas = cv2.resize(
                canvas,
                (int(round(orig_w * disp_scale)), int(round(orig_h * disp_scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        img_h, img_w = canvas.shape[:2]
        thickness = max(2, int(round(min(img_h, img_w) / 360)))
        font_scale = max(0.40, min(0.68, min(img_h, img_w) / 1150.0))
        placed_labels: List[Tuple[int, int, int, int]] = []

        def _rect_overlaps(r1: Tuple[int, int, int, int], r2: Tuple[int, int, int, int]) -> bool:
            return not (r1[2] <= r2[0] or r1[0] >= r2[2] or r1[3] <= r2[1] or r1[1] >= r2[3])

        for det in detections:
            x1, y1, x2, y2 = [int(round(v * disp_scale)) for v in det["bbox"]]
            x1 = max(0, min(img_w - 1, x1))
            y1 = max(0, min(img_h - 1, y1))
            x2 = max(0, min(img_w - 1, x2))
            y2 = max(0, min(img_h - 1, y2))

            category = det["category"]
            conf_pct = det["confidence"] * 100.0
            severity = det["severity"]
            box_color = CATEGORY_COLORS_BGR.get(category, (22, 115, 249))
            sev_color = SEVERITY_COLORS_BGR.get(severity, box_color)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness)

            # Corner accents
            corner = max(8, min(20, (x2 - x1) // 4, (y2 - y1) // 4))
            for cx, cy, dx, dy in (
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ):
                cv2.line(canvas, (cx, cy), (cx + dx * corner, cy), sev_color, thickness + 1)
                cv2.line(canvas, (cx, cy), (cx, cy + dy * corner), sev_color, thickness + 1)

            prefix = f"#{det['track_id']} " if det.get("track_id") is not None else f"#{det.get('id', '')} " if det.get("id") is not None else ""
            label = f"{prefix}{category} {conf_pct:.0f}% [{severity}]{label_suffix}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            pad_x, pad_y = 5, 4
            box_w = tw + pad_x * 2
            box_h = th + pad_y * 2

            # Collision-free vertical label placement
            cand_x1 = max(0, min(img_w - box_w, x1))
            cand_y1 = max(0, y1 - box_h - 2)
            candidate_positions = [
                (cand_x1, cand_y1),
                (cand_x1, min(img_h - box_h, y2 + 2)),
                (cand_x1, max(0, min(img_h - box_h, y1 + 2))),
            ]
            # Add vertical nudges if crowded
            for step in range(1, 6):
                candidate_positions.append((cand_x1, max(0, cand_y1 - step * (box_h + 2))))
                candidate_positions.append((cand_x1, min(img_h - box_h, y1 + step * (box_h + 2))))

            chosen_rect = (cand_x1, cand_y1, min(img_w, cand_x1 + box_w), min(img_h, cand_y1 + box_h))
            for cx, cy in candidate_positions:
                rect = (cx, cy, min(img_w, cx + box_w), min(img_h, cy + box_h))
                if not any(_rect_overlaps(rect, prev) for prev in placed_labels):
                    chosen_rect = rect
                    break

            placed_labels.append(chosen_rect)
            lx1, ly1, lx2, ly2 = chosen_rect
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), box_color, -1)

            # Choose dark text on bright yellow backgrounds for crisp legibility
            luminance = 0.114 * box_color[0] + 0.587 * box_color[1] + 0.299 * box_color[2]
            text_color = (15, 23, 42) if luminance > 155 else (255, 255, 255)
            cv2.putText(
                canvas,
                label,
                (lx1 + pad_x, ly2 - pad_y - baseline // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                1,
                cv2.LINE_AA,
            )

        return canvas

    def _run_yolo_single(
        self,
        bgr_frame: np.ndarray,
        conf: float,
        iou: float,
        device: str,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        orig_w: int = 0,
        orig_h: int = 0,
    ) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
        """Run YOLO predict on one frame/tile and map coordinates back to original space."""
        with self._lock:
            results = self._model.predict(
                source=bgr_frame,
                conf=conf,
                iou=iou,
                verbose=False,
                device=device,
            )

        out: List[Dict[str, Any]] = []
        seg_mask_full: Optional[np.ndarray] = None
        result = results[0] if results else None
        if result is None or result.boxes is None or len(result.boxes) == 0:
            return out, seg_mask_full

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy()

        fh, fw = bgr_frame.shape[:2]
        frame_area = float(max(1, (orig_w or fw) * (orig_h or fh)))

        # Capture YOLO segmentation polygons if a `-seg` model is loaded
        if getattr(result, "masks", None) is not None and result.masks is not None and orig_w and orig_h:
            seg_mask_full = np.zeros((orig_h, orig_w), dtype=np.uint8)
            try:
                for poly in result.masks.xy:
                    if len(poly) >= 3:
                        pts = np.round(
                            np.stack(
                                [poly[:, 0] * scale_x + offset_x, poly[:, 1] * scale_y + offset_y],
                                axis=1,
                            )
                        ).astype(np.int32)
                        cv2.fillPoly(seg_mask_full, [pts], 255)
            except Exception:
                seg_mask_full = None

        for box, score, cls_idx in zip(boxes_xyxy, confs, clss):
            x1 = max(0.0, float(box[0]) * scale_x + offset_x)
            y1 = max(0.0, float(box[1]) * scale_y + offset_y)
            x2 = max(0.0, float(box[2]) * scale_x + offset_x)
            y2 = max(0.0, float(box[3]) * scale_y + offset_y)
            if orig_w and orig_h:
                x1 = min(float(orig_w), x1)
                x2 = min(float(orig_w), x2)
                y1 = min(float(orig_h), y1)
                y2 = min(float(orig_h), y2)
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)

            raw_class = self._raw_classes.get(int(cls_idx), str(int(cls_idx)))
            category = self.map_class(raw_class)
            out.append(
                {
                    "category": category,
                    "raw_class": raw_class,
                    "confidence": round(float(score), 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "area_percentage": round((bw * bh / frame_area) * 100.0, 2),
                    "source": "yolo",
                }
            )
        return out, seg_mask_full

    def detect_image(
        self,
        original_bgr: np.ndarray,
        inference_bgr: np.ndarray,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        runtime_cfg: Optional[RuntimeSettings] = None,
        full_road_analysis: bool = True,
    ) -> DetectionRunResult:
        """
        Run full road surface analysis:
        1. Road surface segmentation (excludes sky/trees/vehicles/buildings)
        2. Global YOLO pass + Overlapping Tiled YOLO pass (preserves small cracks on large images)
        3. OpenCV Crack + Pothole/Deterioration hybrid analysis inside road_mask
        4. Class-aware IoU + IoS deduplication & area/severity analytics
        """
        self.ensure_loaded()
        cfg = runtime_cfg or load_runtime_settings()
        conf = conf_threshold if conf_threshold is not None else cfg.confidence_threshold
        iou = iou_threshold if iou_threshold is not None else cfg.iou_threshold
        device = self._resolve_device(cfg.inference_device)
        self._device = device

        orig_h, orig_w = original_bgr.shape[:2]
        frame_area = float(max(1, orig_h * orig_w))
        t0 = time.perf_counter()

        # 1. Identify visible road surface
        road_res: Optional[RoadMaskResult] = None
        if full_road_analysis and cfg.enable_road_masking:
            road_res = segment_road_surface(original_bgr)
            road_mask = road_res.mask
            road_pixels = road_res.road_pixel_count
        else:
            road_mask = np.full((orig_h, orig_w), 255, dtype=np.uint8)
            road_pixels = int(frame_area)

        # 2. Global YOLO pass on preprocessed frame
        candidates, yolo_seg_mask = self._run_yolo_single(
            bgr_frame=inference_bgr,
            conf=conf,
            iou=iou,
            device=device,
            offset_x=0.0,
            offset_y=0.0,
            scale_x=scale_x,
            scale_y=scale_y,
            orig_w=orig_w,
            orig_h=orig_h,
        )

        # 3. Overlapping Tiled / Sliding-Window YOLO pass on full-res road regions
        tiles_processed = 0
        if full_road_analysis and cfg.enable_tiled_inference:
            # Determine work resolution for tiling: keep full resolution up to max_inference_dim,
            # or upscale tiny images so tiles cover distinct pavement quadrants.
            tile_sz = cfg.tile_size
            longest = max(orig_w, orig_h)
            if longest > int(tile_sz * 1.15):
                tiles = _generate_tiles(orig_w, orig_h, tile_size=tile_sz, overlap=cfg.tile_overlap)
                for x1, y1, x2, y2 in tiles:
                    tile_road = road_mask[y1:y2, x1:x2]
                    if np.count_nonzero(tile_road) < 0.05 * tile_road.size:
                        continue  # Skip non-road sky/building/tree tiles
                    tile_bgr = original_bgr[y1:y2, x1:x2]
                    tile_enh, _ = enhance_road_frame(
                        tile_bgr,
                        enable_denoise=cfg.enable_denoise,
                        enable_clahe=cfg.enable_clahe,
                    )
                    tile_dets, tile_seg = self._run_yolo_single(
                        bgr_frame=tile_enh,
                        conf=conf,
                        iou=iou,
                        device=device,
                        offset_x=float(x1),
                        offset_y=float(y1),
                        scale_x=1.0,
                        scale_y=1.0,
                        orig_w=orig_w,
                        orig_h=orig_h,
                    )
                    candidates.extend(tile_dets)
                    if tile_seg is not None:
                        yolo_seg_mask = tile_seg if yolo_seg_mask is None else cv2.bitwise_or(yolo_seg_mask, tile_seg)
                    tiles_processed += 1

        # 4. Filter out YOLO detections wholly outside identified road surface
        if full_road_analysis and cfg.enable_road_masking and road_res is not None and not road_res.fallback_full_frame:
            road_filtered: List[Dict[str, Any]] = []
            for d in candidates:
                bx1, by1, bx2, by2 = [int(round(v)) for v in d["bbox"]]
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(orig_w, bx2), min(orig_h, by2)
                if bx2 <= bx1 or by2 <= by1:
                    continue
                roi = road_mask[by1:by2, bx1:bx2]
                in_road_ratio = np.count_nonzero(roi) / float(max(1, roi.size))
                if in_road_ratio >= 0.20:
                    road_filtered.append(d)
            candidates = road_filtered

        # 5. OpenCV Crack + Pothole / Surface Deterioration Hybrid Analysis
        crack_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        pothole_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        det_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

        if full_road_analysis and cfg.enable_cv_hybrid:
            crack_res = analyze_cracks(original_bgr, road_mask, min_confidence=max(0.22, conf))
            pothole_res = analyze_potholes_and_deterioration(
                original_bgr, road_mask, min_confidence=max(0.25, conf)
            )
            crack_mask = crack_res.crack_mask
            pothole_mask = pothole_res.pothole_mask
            det_mask = pothole_res.deterioration_mask

            # Add OpenCV detections where YOLO did not already detect an overlapping box
            yolo_only = [d for d in candidates if d.get("source") == "yolo"]
            for cv_det in crack_res.detections + pothole_res.detections:
                overlaps_yolo = any(
                    _box_iou(y["bbox"], cv_det["bbox"]) >= 0.28
                    or _box_ios(y["bbox"], cv_det["bbox"]) >= 0.45
                    for y in yolo_only
                )
                if not overlaps_yolo:
                    candidates.append(cv_det)

        # 6. Deduplicate & enforce max_detections limit
        merged = _merge_detections(candidates, iou_threshold=iou, max_detections=cfg.max_detections)

        # 7. Enrich with severity scores, counts, and mask/bbox pixel area analytics
        detections: List[Dict[str, Any]] = []
        category_counts: Dict[str, int] = {cat: 0 for cat in CANONICAL_CATEGORIES}
        severity_counts: Dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        bbox_union_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

        for idx, item in enumerate(merged, start=1):
            x1, y1, x2, y2 = item["bbox"]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            cat = item["category"]
            if cat not in category_counts:
                cat = "Surface deterioration"
            area_pct = round((bw * bh / frame_area) * 100.0, 2)
            severity, severity_score = estimate_detection_severity(
                category=cat,
                confidence=float(item["confidence"]),
                area_percentage=area_pct,
                bbox_aspect_ratio=bw / bh,
                cfg=cfg,
            )

            bbox_union_mask[int(y1):int(y2), int(x1):int(x2)] = 1
            category_counts[cat] = category_counts.get(cat, 0) + 1
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

            detections.append(
                {
                    "id": idx,
                    "category": cat,
                    "raw_class": item["raw_class"],
                    "confidence": round(float(item["confidence"]), 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "area_percentage": area_pct,
                    "severity": severity,
                    "severity_score": severity_score,
                    "source": item.get("source", "yolo"),
                }
            )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        bbox_pixels = int(np.count_nonzero(bbox_union_mask))
        bbox_area_pct = round((bbox_pixels / float(max(1, road_pixels))) * 100.0, 2)

        # Combine exact pixel masks where available (YOLO seg masks + OpenCV damage masks)
        combined_damage_mask = cv2.bitwise_or(crack_mask, cv2.bitwise_or(pothole_mask, det_mask))
        if yolo_seg_mask is not None:
            combined_damage_mask = cv2.bitwise_or(combined_damage_mask, yolo_seg_mask)
        combined_damage_mask = cv2.bitwise_and(combined_damage_mask, road_mask)

        mask_pixels = int(np.count_nonzero(combined_damage_mask))
        # Fall back to bbox union area when segmentation masks are empty
        effective_damaged_pixels = mask_pixels if mask_pixels > 0 else bbox_pixels
        damaged_area_pct = round(
            min(100.0, (effective_damaged_pixels / float(max(1, road_pixels))) * 100.0), 2
        )

        avg_conf = (
            round(sum(d["confidence"] for d in detections) / len(detections), 4)
            if detections
            else 0.0
        )
        overall_sev = estimate_overall_severity(detections, damaged_area_pct, cfg)

        nonzero_cats = [(k, v) for k, v in category_counts.items() if v > 0]
        primary_cat = max(nonzero_cats, key=lambda kv: kv[1])[0] if nonzero_cats else "None"
        recommendations = generate_recommendations(category_counts, overall_sev, detections)

        # Build visual layers
        mask_layers = {
            "pothole": cv2.bitwise_or(pothole_mask, yolo_seg_mask) if yolo_seg_mask is not None else pothole_mask,
            "crack": crack_mask,
            "deterioration": det_mask,
        }
        annotated = self.draw_detections(
            original_bgr,
            detections,
            damage_mask_layers=mask_layers if full_road_analysis else None,
        )

        # Build mask-only overlay image for dedicated inspection view
        mask_overlay_bgr = None
        if full_road_analysis:
            mask_overlay_bgr = self.draw_detections(
                road_res.overlay_bgr if road_res is not None else original_bgr,
                detections,
                damage_mask_layers=mask_layers,
            )

        total_potholes = category_counts.get("Pothole", 0)
        total_cracks = (
            category_counts.get("Longitudinal crack", 0)
            + category_counts.get("Transverse crack", 0)
            + category_counts.get("Alligator crack", 0)
        )
        area_metrics = {
            "total_potholes": total_potholes,
            "total_cracks": total_cracks,
            "total_surface_deterioration": category_counts.get("Surface deterioration", 0),
            "damage_bbox_area_pixels": bbox_pixels,
            "damage_bbox_area_percentage": bbox_area_pct,
            "damage_mask_pixels": mask_pixels,
            "damaged_pixel_percentage": damaged_area_pct,
            "road_surface_pixels": road_pixels,
            "road_coverage_percentage": road_res.road_coverage_pct if road_res else 100.0,
            "tiles_processed": tiles_processed,
            "yolo_detections": sum(1 for d in detections if d["source"] == "yolo"),
            "cv_hybrid_detections": sum(1 for d in detections if d["source"] == "opencv_cv"),
            "inference_device_used": device,
        }

        return DetectionRunResult(
            annotated_bgr=annotated,
            detections=detections,
            category_counts=category_counts,
            severity_counts=severity_counts,
            average_confidence=avg_conf,
            damaged_area_percentage=damaged_area_pct,
            overall_severity=overall_sev,
            primary_category=primary_cat,
            recommendations=recommendations,
            inference_time_ms=inference_ms,
            road_overlay_bgr=road_res.overlay_bgr if road_res is not None else None,
            mask_overlay_bgr=mask_overlay_bgr,
            area_metrics=area_metrics,
        )


detector_service = RoadDamageDetector()
