"""Dedicated OpenCV crack detection, false-positive filtering, and morphology classification."""

from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np


@dataclass
class CrackAnalysisResult:
    """Output of the OpenCV crack segmentation & classification module."""

    crack_mask: np.ndarray              # uint8 (0 or 255) pixel crack mask
    detections: List[Dict[str, Any]]    # Candidate crack detections in original coordinates


def _build_marking_exclusion_mask(bgr_img: np.ndarray) -> np.ndarray:
    """Exclude white and yellow painted road lane markings so paint edges aren't flagged as cracks."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    _, s_ch, v_ch = cv2.split(hsv)
    white_paint = (v_ch >= 182) & (s_ch <= 50)
    yellow_paint = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38) & (s_ch >= 65) & (v_ch >= 110)
    paint = (white_paint | yellow_paint).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.dilate(paint, k, iterations=1)


def analyze_cracks(
    bgr_img: np.ndarray,
    road_mask: np.ndarray,
    min_confidence: float = 0.25,
) -> CrackAnalysisResult:
    """
    Detect thin, longitudinal, transverse, and alligator cracks inside `road_mask` using
    multi-scale Black-Hat morphology, adaptive thresholding, Canny edges, and shape filtering.
    """
    h, w = bgr_img.shape[:2]
    frame_area = float(max(1, h * w))

    # Work at standardized resolution (~640-960px longest side) for scale-invariant morphology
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

    # Erode road mask slightly to avoid road-shoulder boundary edges
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    safe_road = cv2.erode(work_road, erode_k, iterations=1)
    if np.count_nonzero(safe_road) == 0:
        safe_road = work_road

    paint_mask = _build_marking_exclusion_mask(work_bgr)
    valid_zone = (safe_road > 0) & (paint_mask == 0)

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(blurred)

    # Multi-scale Black-Hat isolates dark crack troughs while ignoring broad shadows
    bh_small = cv2.morphologyEx(
        enhanced_gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
        borderType=cv2.BORDER_REPLICATE,
    )
    bh_med = cv2.morphologyEx(
        enhanced_gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)),
        borderType=cv2.BORDER_REPLICATE,
    )
    bh = cv2.max(bh_small, bh_med)

    road_bh_vals = bh[valid_zone]
    if road_bh_vals.size == 0:
        return CrackAnalysisResult(crack_mask=np.zeros((h, w), dtype=np.uint8), detections=[])

    # Adaptive threshold relative to road surface black-hat noise floor
    mean_bh = float(np.mean(road_bh_vals))
    std_bh = float(np.std(road_bh_vals))
    bh_thresh = max(24.0, mean_bh + 2.1 * std_bh)
    bh_bin = ((bh.astype(np.float32) >= bh_thresh) & valid_zone).astype(np.uint8) * 255

    # Local adaptive threshold + Canny support for crack continuity
    adapt = cv2.adaptiveThreshold(
        enhanced_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        10,
    )
    edges = cv2.Canny(enhanced_gray, 55, 145)
    edge_support = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    # Require Black-Hat response supported by either adaptive darkness or crisp edge
    combined = cv2.bitwise_and(bh_bin, cv2.bitwise_or(adapt, edge_support))
    combined[~valid_zone] = 0

    # Remove tiny asphalt grain specks, then bridge short crack gaps
    combined = cv2.morphologyEx(
        combined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    )
    bridged = cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )

    # Keep only coherent crack components (filter normal asphalt texture & blobs)
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    clean_work_mask = np.zeros((sh, sw), dtype=np.uint8)
    kept_regions: List[Dict[str, Any]] = []

    for lbl in range(1, num_cc):
        x, y, bw, bh_box, area = stats[lbl]
        span = max(bw, bh_box)
        if span < 38 or area < 75:
            continue

        # Reject solid broad blobs (shadows/patches) by checking crack-to-box fill ratio
        box_area = float(max(1, bw * bh_box))
        fill_ratio = area / box_area
        if fill_ratio > 0.62 and min(bw, bh_box) > 22:
            continue

        comp_mask = (labels == lbl).astype(np.uint8)
        # Measure black-hat SNR inside the component
        comp_bh_mean = float(np.mean(bh[comp_mask > 0]))
        snr = (comp_bh_mean - mean_bh) / max(1.0, std_bh)
        if snr < 2.1:
            continue

        clean_work_mask[comp_mask > 0] = 255

        # Group nearby components? Keep individual refined region metrics for clustering
        kept_regions.append(
            {
                "bbox": [x, y, x + bw, y + bh_box],
                "area": area,
                "snr": snr,
            }
        )

    # Cluster nearby crack regions (e.g. alligator crack networks) via moderate dilation
    cluster_mask = cv2.dilate(
        clean_work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1
    )
    c_num, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(cluster_mask, connectivity=8)

    inv_scale = 1.0 / scale
    detections: List[Dict[str, Any]] = []

    for lbl in range(1, c_num):
        x, y, bw, bh_box, _ = c_stats[lbl]
        span = max(bw, bh_box)
        if span < 36:
            continue

        roi_crack = clean_work_mask[y : y + bh_box, x : x + bw] > 0
        roi_cluster = c_labels[y : y + bh_box, x : x + bw] == lbl
        crack_pixels_roi = int(np.count_nonzero(roi_crack & roi_cluster))
        if crack_pixels_roi < 65:
            continue

        # Morphology classification: alligator vs longitudinal vs transverse
        aspect = bw / float(max(1, bh_box))
        roi_bh = bh[y : y + bh_box, x : x + bw][roi_crack & roi_cluster]
        snr = (float(np.mean(roi_bh)) - mean_bh) / max(1.0, std_bh)

        # Count sub-segments / branching complexity using un-dilated components inside ROI
        sub_num, _, _, _ = cv2.connectedComponentsWithStats(
            (roi_crack & roi_cluster).astype(np.uint8), connectivity=8
        )
        sub_count = max(1, sub_num - 1)
        box_fill = crack_pixels_roi / float(max(1, bw * bh_box))

        if (min(bw, bh_box) >= 48 and (sub_count >= 3 or (0.55 <= aspect <= 1.75 and crack_pixels_roi >= 260))):
            category = "Alligator crack"
        elif aspect <= 0.68:
            category = "Longitudinal crack"
        elif aspect >= 1.48:
            category = "Transverse crack"
        elif box_fill < 0.25 and sub_count >= 2:
            category = "Alligator crack"
        else:
            category = "Longitudinal crack" if bh_box >= bw else "Transverse crack"

        # Conservative calibrated confidence based on Black-Hat SNR and crack span
        raw_conf = 0.34 + 0.08 * min(4.0, max(0.0, snr - 1.8)) + 0.12 * min(1.0, span / 180.0)
        conf = round(max(0.28, min(0.84, raw_conf)), 4)
        if conf < min_confidence:
            continue

        ox1 = round(x * inv_scale, 2)
        oy1 = round(y * inv_scale, 2)
        ox2 = round((x + bw) * inv_scale, 2)
        oy2 = round((y + bh_box) * inv_scale, 2)
        area_pct = round(((ox2 - ox1) * (oy2 - oy1) / frame_area) * 100.0, 2)
        pixel_area_orig = int(round(crack_pixels_roi * (inv_scale ** 2)))

        detections.append(
            {
                "category": category,
                "raw_class": "opencv_crack",
                "confidence": conf,
                "bbox": [ox1, oy1, ox2, oy2],
                "area_percentage": area_pct,
                "mask_pixels": pixel_area_orig,
                "source": "opencv_cv",
            }
        )

    final_mask = (
        cv2.resize(clean_work_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if scale != 1.0
        else clean_work_mask
    )
    return CrackAnalysisResult(crack_mask=final_mask, detections=detections)
