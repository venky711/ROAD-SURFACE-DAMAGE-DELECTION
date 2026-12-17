"""Configurable preliminary severity estimation and smart recommendation engine."""

from typing import Dict, List, Tuple

from app.core.settings_store import RuntimeSettings


SEVERITY_DISCLAIMER = (
    "Preliminary Estimate Only: Severity levels and damaged area percentages are derived "
    "from 2D visual bounding-box features and model confidence. They do not represent "
    "certified pavement engineering measurements, structural safety ratings, or real-world "
    "physical dimensions (which require camera calibration or depth sensing)."
)

# Relative structural concern weight by canonical road damage class
CATEGORY_RISK_WEIGHTS: Dict[str, float] = {
    "Pothole": 1.00,
    "Alligator crack": 0.95,
    "Transverse crack": 0.72,
    "Longitudinal crack": 0.68,
    "Surface deterioration": 0.65,
    "Other surface damage": 0.60,
}

SEVERITY_RANK: Dict[str, int] = {
    "NONE": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


def score_to_severity(score: float, cfg: RuntimeSettings) -> str:
    """Map a normalized [0, 1] severity score to LOW/MEDIUM/HIGH/CRITICAL."""
    if score <= cfg.severity_low_max:
        return "LOW"
    if score <= cfg.severity_medium_max:
        return "MEDIUM"
    if score <= cfg.severity_high_max:
        return "HIGH"
    return "CRITICAL"


def estimate_detection_severity(
    category: str,
    confidence: float,
    area_percentage: float,
    bbox_aspect_ratio: float,
    cfg: RuntimeSettings,
) -> Tuple[str, float]:
    """
    Estimate preliminary severity for a single detection using:
    - Relative bounding-box area percentage in frame
    - Damage category risk weight
    - Model detection confidence
    - Visual span / aspect ratio
    """
    category_weight = CATEGORY_RISK_WEIGHTS.get(category, 0.60)

    # Saturate area contribution smoothly around 18% of image frame
    area_factor = min(1.0, area_percentage / 18.0) ** 0.65
    # Long cracks spanning large aspect ratios carry moderate structural spread
    span_factor = min(1.0, max(bbox_aspect_ratio, 1.0 / max(bbox_aspect_ratio, 0.01)) / 6.0)
    conf_factor = max(0.0, min(1.0, confidence))

    raw_score = (
        0.52 * area_factor
        + 0.28 * category_weight
        + 0.12 * conf_factor
        + 0.08 * span_factor
    )
    score = round(max(0.05, min(1.0, raw_score)), 3)
    return score_to_severity(score, cfg), score


def estimate_overall_severity(
    detections: List[Dict],
    total_damaged_area_pct: float,
    cfg: RuntimeSettings,
) -> str:
    """Determine overall image/video severity from individual detections and total area."""
    if not detections:
        return "NONE"

    highest_rank = max(SEVERITY_RANK.get(d["severity"], 1) for d in detections)
    count = len(detections)

    # Escalate when multiple damages cover a broad fraction of the pavement view
    if highest_rank == 4 or total_damaged_area_pct >= 22.0 or (count >= 5 and highest_rank >= 3):
        return "CRITICAL"
    if highest_rank == 3 or total_damaged_area_pct >= 10.0 or count >= 4:
        return "HIGH"
    if highest_rank == 2 or total_damaged_area_pct >= 3.0 or count >= 2:
        return "MEDIUM"
    return "LOW"


def generate_recommendations(
    category_counts: Dict[str, int],
    overall_severity: str,
    detections: List[Dict],
) -> List[Dict[str, str]]:
    """Generate preliminary, non-prescriptive inspection recommendations."""
    recommendations: List[Dict[str, str]] = []

    if not detections:
        recommendations.append(
            {
                "category": "General Surface",
                "severity": "NONE",
                "title": "No Visible Distress Detected",
                "action": (
                    "No road surface damage exceeded the configured confidence threshold. "
                    "Continue routine scheduled monitoring."
                ),
                "priority": "Routine",
            }
        )
        return recommendations

    if overall_severity == "CRITICAL":
        recommendations.append(
            {
                "category": "Urgent Triage",
                "severity": "CRITICAL",
                "title": "Flagged for Urgent Human Inspection",
                "action": (
                    "Preliminary visual indicators show extensive or severe surface distress. "
                    "Prioritize field verification by a qualified road inspection team."
                ),
                "priority": "Urgent",
            }
        )

    templates = {
        "Pothole": (
            "Pothole Inspection & Maintenance Review",
            "Recommend field inspection of the pothole area and scheduling appropriate "
            "pothole patching or localized repair where confirmed.",
            "High",
        ),
        "Alligator crack": (
            "Detailed Structural Pavement Assessment",
            "Alligator (fatigue) cracking may indicate sub-base distress. Recommend detailed "
            "pavement inspection and structural assessment by maintenance engineers.",
            "High",
        ),
        "Longitudinal crack": (
            "Longitudinal Crack Inspection & Sealing",
            "Recommend inspecting crack continuity and applying crack sealing where "
            "appropriate to reduce moisture intrusion.",
            "Medium",
        ),
        "Transverse crack": (
            "Transverse Crack Condition Assessment",
            "Recommend further pavement condition assessment to evaluate thermal or "
            "reflective cracking progression.",
            "Medium",
        ),
        "Surface deterioration": (
            "Surface Deterioration & Ravelling Inspection",
            "Recommend on-site visual verification of aggregate loss or surface spalling "
            "to determine whether preventive surface sealing or resurfacing is warranted.",
            "Standard",
        ),
        "Other surface damage": (
            "General Surface Distress Verification",
            "Recommend on-site visual verification to classify the localized surface "
            "irregularity and determine whether preventive maintenance is needed.",
            "Standard",
        ),
    }

    for category, count in category_counts.items():
        if count <= 0 or category not in templates:
            continue
        title, action, default_priority = templates[category]
        # Find worst severity observed for this category
        cat_severities = [d["severity"] for d in detections if d["category"] == category]
        worst = max(cat_severities, key=lambda s: SEVERITY_RANK.get(s, 0)) if cat_severities else overall_severity
        priority = "Urgent" if worst == "CRITICAL" else default_priority
        recommendations.append(
            {
                "category": category,
                "severity": worst,
                "title": f"{title} ({count} detected)",
                "action": action,
                "priority": priority,
            }
        )

    return recommendations
