"""OpenCV multi-cue road surface region segmentation (perspective-agnostic)."""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class RoadMaskResult:
    """Segmented road pavement mask and visualization overlay."""

    mask: np.ndarray              # uint8 (0 or 255) at original resolution
    road_pixel_count: int
    total_pixels: int
    road_coverage_pct: float
    overlay_bgr: np.ndarray       # Road region highlight + contour visualization
    fallback_full_frame: bool = False


def segment_road_surface(bgr_img: np.ndarray) -> RoadMaskResult:
    """
    Identify the visible road pavement region using color neutrality, sky/vegetation
    suppression, and connected-region selection without assuming bottom-half placement.
    """
    h, w = bgr_img.shape[:2]
    total_pixels = max(1, h * w)

    # Work at <= 640px for fast, consistent morphological operations on CPU
    scale = min(1.0, 640.0 / float(max(h, w)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))
    small = cv2.resize(bgr_img, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_img

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    _, a_ch, b_ch = cv2.split(lab)

    # 1. Exclude vegetation (green/yellow-green foliage & grass)
    veg_mask = (h_ch >= 30) & (h_ch <= 95) & (s_ch >= 42) & (v_ch >= 30)

    # 2. Exclude vivid colored vehicles/signs/buildings
    vivid_mask = s_ch > 78

    # 3. Exclude bright sky / snow / blown-out clouds
    sky_blue_mask = (h_ch >= 90) & (h_ch <= 135) & (s_ch >= 35) & (v_ch >= 115)
    bright_wash_mask = (v_ch >= 205) & (s_ch <= 45)

    # 4. Pavement neutrality in LAB + HSV (asphalt/concrete stays neutral-gray)
    lab_neutral = (np.abs(a_ch.astype(np.int16) - 128) <= 18) & (
        np.abs(b_ch.astype(np.int16) - 128) <= 22
    )
    lum_valid = (v_ch >= 14) & (v_ch <= 205)

    candidate = (
        lab_neutral
        & lum_valid
        & (~veg_mask)
        & (~vivid_mask)
        & (~sky_blue_mask)
        & (~bright_wash_mask)
    ).astype(np.uint8) * 255

    # Remove top-border sky-connected bright blocks even if overcast gray
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    overcast_sky = ((gray >= 170) & (s_ch <= 40)).astype(np.uint8) * 255
    num_sky, sky_labels, sky_stats, _ = cv2.connectedComponentsWithStats(overcast_sky, connectivity=8)
    for lbl in range(1, num_sky):
        y_top = sky_stats[lbl, cv2.CC_STAT_TOP]
        area = sky_stats[lbl, cv2.CC_STAT_AREA]
        if y_top <= int(sh * 0.08) and area >= int(sw * sh * 0.025):
            candidate[sky_labels == lbl] = 0

    # Morphological cleanup: close internal cracks/pothole holes, remove isolated specks
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, k_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_open)

    # Keep dominant pavement components (>= 4% of frame and spanning reasonable width)
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    road_small = np.zeros((sh, sw), dtype=np.uint8)
    min_comp_area = int(sw * sh * 0.035)
    for lbl in range(1, num_cc):
        area = stats[lbl, cv2.CC_STAT_AREA]
        comp_w = stats[lbl, cv2.CC_STAT_WIDTH]
        if area >= min_comp_area and comp_w >= int(sw * 0.18):
            road_small[labels == lbl] = 255

    # Fill remaining interior holes (e.g., bright water puddles inside potholes)
    contours, _ = cv2.findContours(road_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(road_small, contours, -1, 255, thickness=cv2.FILLED)

    # Resize mask back to original resolution
    if scale < 1.0:
        mask_full = cv2.resize(road_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        mask_full = road_small

    road_pixels = int(np.count_nonzero(mask_full))
    coverage_pct = round((road_pixels / float(total_pixels)) * 100.0, 2)

    # Fallback: if road segmentation yields <15% (e.g., macro close-up of pure pavement),
    # assume full frame is road surface so real defects are never suppressed.
    fallback = False
    if coverage_pct < 15.0:
        mask_full = np.full((h, w), 255, dtype=np.uint8)
        road_pixels = total_pixels
        coverage_pct = 100.0
        fallback = True

    # Build clean visual overlay for the UI
    overlay = bgr_img.copy()
    tint = np.zeros_like(bgr_img)
    tint[mask_full > 0] = (212, 182, 6)  # Cyan tint over detected road surface
    overlay = cv2.addWeighted(overlay, 0.80, tint, 0.20, 0)
    if not fallback:
        # Darken non-road background slightly so road boundary stands out clearly
        bg_mask = mask_full == 0
        overlay[bg_mask] = (overlay[bg_mask] * 0.45).astype(np.uint8)
        edge_cnts, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, edge_cnts, -1, (212, 182, 6), 2, cv2.LINE_AA)

    return RoadMaskResult(
        mask=mask_full,
        road_pixel_count=road_pixels,
        total_pixels=total_pixels,
        road_coverage_pct=coverage_pct,
        overlay_bgr=overlay,
        fallback_full_frame=fallback,
    )
