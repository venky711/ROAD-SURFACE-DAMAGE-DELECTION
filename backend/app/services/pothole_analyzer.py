"""Dedicated OpenCV pothole and surface deterioration detection using boundary, texture, and shape cues."""

from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np


@dataclass
class PotholeAnalysisResult:
    """Output bundle for OpenCV pothole & surface deterioration analysis."""

    pothole_mask: np.ndarray
    deterioration_mask: np.ndarray
    detections: List[Dict[str, Any]]


def analyze_potholes_and_deterioration(
    bgr_img: np.ndarray,
    road_mask: np.ndarray,
    min_confidence: float = 0.25,
) -> PotholeAnalysisResult:
    """
    Detect potholes and surface deterioration inside `road_mask` using:
    - Boundary gradient strength (Sobel rim contrast)
    - Texture energy difference (Laplacian roughness vs road median)
    - Interior contrast / puddle specular reflection + rim contrast
    - Geometric shape plausibility (area, aspect ratio, contour solidity)
    """
    h, w = bgr_img.shape[:2]
    frame_area = float(max(1, h * w))

    scale = 1.0
    longest = max(h, w)
    if longest < 640:
        scale = 640.0 / float(longest)
    elif longest > 960:
        scale = 960.0 / float(longest)

    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    work_bgr = (
        cv2.resize(
            bgr_img,
            (sw, sh),
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )
        if scale != 1.0
        else bgr_img
    )
    work_road = (
        cv2.resize(road_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        if scale != 1.0
        else road_mask
    )

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    safe_road = cv2.erode(work_road, erode_k, iterations=1)
    if np.count_nonzero(safe_road) == 0:
        safe_road = work_road

    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    _, s_ch, v_ch = cv2.split(hsv)
    # Exclude yellow/bright-white road markings
    paint = ((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38) & (s_ch >= 65)) | (
        (v_ch >= 205) & (s_ch <= 40)
    )
    valid_zone = (safe_road > 0) & (~paint)
    road_area_work = float(max(1, np.count_nonzero(valid_zone)))

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)

    # 1. Surface boundary gradient map
    gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    # 2. Local texture roughness (Laplacian energy smoothed over neighborhood)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    tex_energy = cv2.GaussianBlur(lap, (15, 15), 0)
    road_tex_vals = tex_energy[valid_zone]
    if road_tex_vals.size == 0:
        empty = np.zeros((h, w), dtype=np.uint8)
        return PotholeAnalysisResult(pothole_mask=empty, deterioration_mask=empty, detections=[])

    tex_med = float(np.median(road_tex_vals))
    tex_std = float(np.std(road_tex_vals))

    # 3. Depression / puddle candidate maps:
    # A) Dark depressions via large Black-Hat
    bh_large = cv2.morphologyEx(
        clahe,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)),
        borderType=cv2.BORDER_REPLICATE,
    )
    bh_vals = bh_large[valid_zone]
    bh_thresh = max(28.0, float(np.mean(bh_vals)) + 1.6 * float(np.std(bh_vals)))
    dark_dep = (bh_large.astype(np.float32) >= bh_thresh) & valid_zone

    # B) Water-filled potholes / bright rimmed basins via Top-Hat + rough rim ring
    th_large = cv2.morphologyEx(
        clahe,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)),
        borderType=cv2.BORDER_REPLICATE,
    )
    th_vals = th_large[valid_zone]
    th_thresh = max(32.0, float(np.mean(th_vals)) + 1.8 * float(np.std(th_vals)))
    puddle_cand = (th_large.astype(np.float32) >= th_thresh) & (s_ch <= 45) & valid_zone

    # C) High-roughness surface deterioration zones
    rough_thresh = max(12.0, tex_med + 1.35 * tex_std)
    rough_zone = (tex_energy >= rough_thresh) & valid_zone

    # Combine candidate regions cleanly
    pothole_cand = ((dark_dep | puddle_cand).astype(np.uint8)) * 255
    pothole_cand = cv2.morphologyEx(
        pothole_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    pothole_cand = cv2.morphologyEx(
        pothole_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )

    rough_cand = (rough_zone.astype(np.uint8)) * 255
    rough_cand = cv2.morphologyEx(
        rough_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    rough_cand = cv2.morphologyEx(
        rough_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    pothole_work_mask = np.zeros((sh, sw), dtype=np.uint8)
    det_work_mask = np.zeros((sh, sw), dtype=np.uint8)
    detections: List[Dict[str, Any]] = []
    inv_scale = 1.0 / scale

    min_area_px = max(380.0, road_area_work * 0.004)
    max_area_px = road_area_work * 0.28
    road_grad_med = float(np.median(grad_mag[valid_zone]))

    # Evaluate pothole contours
    cnts, _ = cv2.findContours(pothole_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_area_px or area > max_area_px:
            continue
        x, y, bw, bh_box = cv2.boundingRect(cnt)
        aspect = bw / float(max(1, bh_box))
        if aspect < 0.28 or aspect > 3.8:
            continue

        hull_area = max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / hull_area
        if solidity < 0.48:
            continue

        # Rim gradient verification (potholes have crisp physical edges unlike soft shadows)
        rim_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.drawContours(rim_mask, [cnt], -1, 255, thickness=4)
        rim_grad = float(np.mean(grad_mag[rim_mask > 0]))
        if rim_grad < max(35.0, road_grad_med * 1.55):
            continue

        # Surrounding ring texture check (especially important for puddle-filled potholes)
        inner_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.drawContours(inner_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        ring_mask = cv2.dilate(inner_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        ring_mask = cv2.bitwise_and(ring_mask, cv2.bitwise_not(inner_mask))
        ring_tex = float(np.mean(tex_energy[ring_mask > 0])) if np.any(ring_mask > 0) else tex_med
        inner_tex = float(np.mean(tex_energy[inner_mask > 0]))
        rim_tex_ratio = max(ring_tex, inner_tex) / max(1.0, tex_med)

        # Require either elevated texture roughness OR strong rim + contrast depression
        if rim_tex_ratio < 1.12 and rim_grad < road_grad_med * 2.2:
            continue

        pothole_work_mask[inner_mask > 0] = 255
        conf = round(
            max(
                0.30,
                min(
                    0.82,
                    0.34
                    + 0.14 * min(2.0, (rim_grad / max(1.0, road_grad_med)) - 1.2)
                    + 0.12 * min(1.5, rim_tex_ratio - 1.0),
                ),
            ),
            4,
        )
        if conf < min_confidence:
            continue

        ox1 = round(x * inv_scale, 2)
        oy1 = round(y * inv_scale, 2)
        ox2 = round((x + bw) * inv_scale, 2)
        oy2 = round((y + bh_box) * inv_scale, 2)
        detections.append(
            {
                "category": "Pothole",
                "raw_class": "opencv_pothole",
                "confidence": conf,
                "bbox": [ox1, oy1, ox2, oy2],
                "area_percentage": round(((ox2 - ox1) * (oy2 - oy1) / frame_area) * 100.0, 2),
                "mask_pixels": int(round(area * (inv_scale ** 2))),
                "source": "opencv_cv",
            }
        )

    # Evaluate broad surface deterioration (spalling / ravelling patches not already inside potholes)
    rough_only = cv2.bitwise_and(
        rough_cand,
        cv2.bitwise_not(
            cv2.dilate(pothole_work_mask, np.ones((11, 11), np.uint8), iterations=1)
        ),
    )
    r_cnts, _ = cv2.findContours(rough_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in r_cnts:
        area = cv2.contourArea(cnt)
        if area < max(900.0, road_area_work * 0.015) or area > road_area_work * 0.35:
            continue
        x, y, bw, bh_box = cv2.boundingRect(cnt)
        inner_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.drawContours(inner_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        patch_tex = float(np.mean(tex_energy[inner_mask > 0]))
        tex_z = (patch_tex - tex_med) / max(1.0, tex_std)
        if tex_z < 1.6:
            continue

        det_work_mask[inner_mask > 0] = 255
        conf = round(max(0.30, min(0.76, 0.32 + 0.12 * min(3.0, tex_z - 1.4))), 4)
        if conf < min_confidence:
            continue

        ox1 = round(x * inv_scale, 2)
        oy1 = round(y * inv_scale, 2)
        ox2 = round((x + bw) * inv_scale, 2)
        oy2 = round((y + bh_box) * inv_scale, 2)
        detections.append(
            {
                "category": "Surface deterioration",
                "raw_class": "opencv_deterioration",
                "confidence": conf,
                "bbox": [ox1, oy1, ox2, oy2],
                "area_percentage": round(((ox2 - ox1) * (oy2 - oy1) / frame_area) * 100.0, 2),
                "mask_pixels": int(round(area * (inv_scale ** 2))),
                "source": "opencv_cv",
            }
        )

    p_full = (
        cv2.resize(pothole_work_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if scale != 1.0
        else pothole_work_mask
    )
    d_full = (
        cv2.resize(det_work_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if scale != 1.0
        else det_work_mask
    )
    return PotholeAnalysisResult(
        pothole_mask=p_full,
        deterioration_mask=d_full,
        detections=detections,
    )
