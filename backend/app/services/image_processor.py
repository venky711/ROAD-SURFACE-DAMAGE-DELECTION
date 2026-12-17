"""OpenCV image validation, quality inspection, resizing, denoising, and CLAHE enhancement."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class PreprocessedImageResult:
    """Output bundle from the OpenCV preprocessing pipeline."""

    original_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    scale_x: float
    scale_y: float
    quality_metrics: Dict[str, Any]


def assess_image_quality(bgr_img: np.ndarray) -> Dict[str, Any]:
    """Compute objective visual quality indicators using OpenCV."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    low_contrast = contrast_std < 28.0
    low_light = mean_brightness < 55.0 or mean_brightness > 215.0
    blurry = laplacian_var < 60.0

    return {
        "sharpness_score": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "needs_contrast_boost": bool(low_contrast or low_light),
        "is_blurry_warning": bool(blurry),
    }


def resize_for_inference(
    bgr_img: np.ndarray, max_dim: int, min_dim: int = 640
) -> Tuple[np.ndarray, float, float]:
    """
    Resize image preserving aspect ratio:
    - Downscale with INTER_AREA when longest side exceeds `max_dim`.
    - Upscale small/thumbnail images with INTER_CUBIC up to `min_dim` so YOLO sees adequate detail.
    """
    height, width = bgr_img.shape[:2]
    longest = max(height, width)
    effective_min = min(min_dim, max_dim)
    if effective_min <= longest <= max_dim:
        return bgr_img.copy(), 1.0, 1.0

    target = max_dim if longest > max_dim else effective_min
    interp = cv2.INTER_AREA if longest > max_dim else cv2.INTER_CUBIC
    scale = target / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=interp)
    scale_x = width / float(new_w)
    scale_y = height / float(new_h)
    return resized, scale_x, scale_y


def enhance_road_frame(
    bgr_img: np.ndarray,
    enable_denoise: bool = True,
    enable_clahe: bool = True,
    force_clahe: bool = False,
) -> Tuple[np.ndarray, Dict[str, bool]]:
    """Apply subtle edge-preserving noise reduction and LAB-space CLAHE without washing out crack textures."""
    processed = bgr_img.copy()
    applied = {"denoised": False, "clahe_applied": False}

    if enable_denoise:
        # Light bilateral blend reduces high-frequency sensor grain while preserving fine crack edges for YOLO
        filtered = cv2.bilateralFilter(processed, d=3, sigmaColor=15, sigmaSpace=15)
        processed = cv2.addWeighted(processed, 0.7, filtered, 0.3, 0)
        applied["denoised"] = True

    if enable_clahe or force_clahe:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clip = 1.6 if force_clahe else 1.2
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_ch)
        merged = cv2.merge((l_enhanced, a_ch, b_ch))
        clahe_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        # Blend with original to keep luminance distribution aligned with RDD2022 training images
        alpha = 0.65 if force_clahe else 0.45
        processed = cv2.addWeighted(processed, 1.0 - alpha, clahe_bgr, alpha, 0)
        applied["clahe_applied"] = True

    return processed, applied


def preprocess_image_file(
    image_path: Path,
    max_inference_dim: int = 1280,
    enable_denoise: bool = True,
    enable_clahe: bool = True,
) -> PreprocessedImageResult:
    """Load an image safely with EXIF orientation handling and run OpenCV preprocessing."""
    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb_np = np.array(pil_img)

    original_bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    orig_h, orig_w = original_bgr.shape[:2]

    quality = assess_image_quality(original_bgr)
    resized_bgr, scale_x, scale_y = resize_for_inference(original_bgr, max_inference_dim)
    enhanced_bgr, applied = enhance_road_frame(
        resized_bgr,
        enable_denoise=enable_denoise,
        enable_clahe=enable_clahe,
        force_clahe=quality["needs_contrast_boost"],
    )

    quality_metrics = {
        "original_width": orig_w,
        "original_height": orig_h,
        "inference_width": int(enhanced_bgr.shape[1]),
        "inference_height": int(enhanced_bgr.shape[0]),
        "was_resized": scale_x != 1.0 or scale_y != 1.0,
        **quality,
        **applied,
    }

    return PreprocessedImageResult(
        original_bgr=original_bgr,
        enhanced_bgr=enhanced_bgr,
        scale_x=scale_x,
        scale_y=scale_y,
        quality_metrics=quality_metrics,
    )
