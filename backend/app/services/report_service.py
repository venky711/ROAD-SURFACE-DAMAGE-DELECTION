"""ReportLab PDF generation service for road surface damage analysis reports."""

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image as PILImage
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import settings
from app.services.severity_service import SEVERITY_DISCLAIMER


NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
ELECTRIC_BLUE = colors.HexColor("#0284C7")
CYAN = colors.HexColor("#06B6D4")

SEVERITY_BADGE_COLORS = {
    "NONE": colors.HexColor("#64748B"),
    "LOW": colors.HexColor("#10B981"),
    "MEDIUM": colors.HexColor("#F59E0B"),
    "HIGH": colors.HexColor("#F97316"),
    "CRITICAL": colors.HexColor("#EF4444"),
}


def _fit_image_to_box(img_path: Path, max_w: float, max_h: float) -> RLImage:
    """Load an image into a ReportLab Image flowable preserving aspect ratio."""
    with PILImage.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        buf.seek(0)

    scale = min(max_w / max(1, w), max_h / max(1, h))
    return RLImage(buf, width=w * scale, height=h * scale)


def _build_statistics_chart(
    category_counts: Dict[str, int],
    severity_counts: Dict[str, int],
) -> Drawing:
    """Create a clean vector bar chart summarizing damage categories and severities."""
    drawing = Drawing(490, 185)
    drawing.add(
        String(
            10,
            170,
            "Damage Category & Severity Breakdown",
            fontName="Helvetica-Bold",
            fontSize=10,
            fillColor=NAVY,
        )
    )

    # Left chart: Category counts
    cat_labels = ["Pothole", "Long.\nCrack", "Trans.\nCrack", "Allig.\nCrack", "Deterior."]
    cat_keys = [
        "Pothole",
        "Longitudinal crack",
        "Transverse crack",
        "Alligator crack",
        "Surface deterioration",
    ]
    cat_vals = [int(category_counts.get(k, 0)) for k in cat_keys]
    cat_vals[4] += int(category_counts.get("Other surface damage", 0))

    bc1 = VerticalBarChart()
    bc1.x = 25
    bc1.y = 32
    bc1.height = 115
    bc1.width = 215
    bc1.data = [cat_vals]
    bc1.strokeColor = BORDER
    bc1.valueAxis.valueMin = 0
    bc1.valueAxis.valueMax = max(3, max(cat_vals) + 1)
    bc1.valueAxis.valueStep = max(1, (bc1.valueAxis.valueMax + 3) // 4)
    bc1.categoryAxis.categoryNames = cat_labels
    bc1.categoryAxis.labels.fontSize = 7
    bc1.bars[0].fillColor = ELECTRIC_BLUE
    drawing.add(bc1)

    # Right chart: Severity distribution
    sev_keys = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    sev_vals = [int(severity_counts.get(k, 0)) for k in sev_keys]

    bc2 = VerticalBarChart()
    bc2.x = 285
    bc2.y = 32
    bc2.height = 115
    bc2.width = 185
    bc2.data = [sev_vals]
    bc2.strokeColor = BORDER
    bc2.valueAxis.valueMin = 0
    bc2.valueAxis.valueMax = max(3, max(sev_vals) + 1)
    bc2.valueAxis.valueStep = max(1, (bc2.valueAxis.valueMax + 3) // 4)
    bc2.categoryAxis.categoryNames = sev_keys
    bc2.categoryAxis.labels.fontSize = 7
    bc2.bars[0].fillColor = CYAN
    drawing.add(bc2)

    return drawing


def _draw_page_footer(canvas, doc, report_date_str: str, analysis_code: str) -> None:
    """Draw consistent professional footer on every PDF page."""
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        18 * mm,
        9 * mm,
        f"{settings.APP_NAME} | Analysis {analysis_code} | Generated {report_date_str}",
    )
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_analysis_pdf(
    output_pdf_path: Path,
    analysis_code: str,
    created_at: datetime,
    media_type: str,
    original_filename: str,
    original_image_path: Path,
    annotated_image_path: Path,
    total_detections: int,
    primary_category: str,
    overall_severity: str,
    average_confidence: float,
    damaged_area_percentage: float,
    category_counts: Dict[str, int],
    severity_counts: Dict[str, int],
    detections: List[Dict[str, Any]],
    recommendations: List[Dict[str, str]],
    processing_metadata: Dict[str, Any],
) -> Path:
    """Generate a comprehensive PDF report for a road damage analysis."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    analyzed_at = created_at.strftime("%Y-%m-%d %H:%M:%S UTC")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.white,
        fontName="Helvetica-Bold",
    )
    subtitle_style = ParagraphStyle(
        "ReportSub",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#BAE6FD"),
    )
    section_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
        fontName="Helvetica-Bold",
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12.5,
        textColor=SLATE,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#475569"),
    )

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title=f"Road Surface Damage Report - {analysis_code}",
    )

    elements: List[Any] = []

    # 1. Header Banner
    banner_data = [
        [
            Paragraph(settings.APP_NAME, title_style),
            Paragraph(
                f"<b>Analysis ID:</b> {analysis_code}<br/>"
                f"<b>Analyzed:</b> {analyzed_at}<br/>"
                f"<b>Media Type:</b> {media_type.upper()}",
                subtitle_style,
            ),
        ]
    ]
    banner_table = Table(banner_data, colWidths=[110 * mm, 64 * mm])
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 11),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
            ]
        )
    )
    elements.append(banner_table)
    elements.append(Spacer(1, 8))

    # 2. Summary KPI Table
    elements.append(Paragraph("Executive Inspection Summary", section_style))
    sev_color = SEVERITY_BADGE_COLORS.get(overall_severity, SLATE)
    summary_rows = [
        ["Source File", original_filename, "Overall Severity (Est.)", overall_severity],
        ["Total Damage Instances", str(total_detections), "Primary Category", primary_category],
        [
            "Potholes / Cracks",
            f"{processing_metadata.get('total_potholes', 0)} / {processing_metadata.get('total_cracks', 0)}",
            "Approx. Damaged Area",
            f"{damaged_area_percentage:.2f}% of road",
        ],
        [
            "Average Confidence",
            f"{average_confidence * 100:.1f}%",
            "Road / Mask Pixels",
            f"{processing_metadata.get('road_surface_pixels', '-')} / {processing_metadata.get('damage_mask_pixels', '-')}",
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[38 * mm, 49 * mm, 42 * mm, 45 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
                ("TEXTCOLOR", (3, 0), (3, 0), colors.white),
                ("BACKGROUND", (3, 0), (3, 0), sev_color),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 8))

    # 3. Visual Inspection Comparison (Original vs Annotated)
    if original_image_path.exists() and annotated_image_path.exists():
        elements.append(Paragraph("Visual Inspection Comparison", section_style))
        orig_rl = _fit_image_to_box(original_image_path, 82 * mm, 64 * mm)
        ann_rl = _fit_image_to_box(annotated_image_path, 82 * mm, 64 * mm)
        img_table = Table(
            [
                [Paragraph("<b>Original Uploaded Image</b>", body_style), Paragraph("<b>AI Annotated Detections</b>", body_style)],
                [orig_rl, ann_rl],
            ],
            colWidths=[87 * mm, 87 * mm],
        )
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(img_table)
        elements.append(Spacer(1, 8))

    # 4. Damage Statistics Chart
    elements.append(Paragraph("Damage Distribution Statistics", section_style))
    elements.append(_build_statistics_chart(category_counts, severity_counts))
    elements.append(Spacer(1, 6))

    # 5. Detailed Detection Breakdown Table
    elements.append(Paragraph("Detection Breakdown", section_style))
    if detections:
        det_rows = [["#", "Damage Class", "Raw Label", "Confidence", "Box Area %", "Est. Severity"]]
        for d in detections[:30]:
            det_rows.append(
                [
                    str(d.get("id", "")),
                    str(d.get("category", "")),
                    str(d.get("raw_class", "")),
                    f"{float(d.get('confidence', 0)) * 100:.1f}%",
                    f"{float(d.get('area_percentage', 0)):.2f}%",
                    str(d.get("severity", "")),
                ]
            )
        det_table = Table(det_rows, colWidths=[12 * mm, 48 * mm, 28 * mm, 26 * mm, 28 * mm, 32 * mm])
        det_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(det_table)
    else:
        elements.append(
            Paragraph("No damage instances met the configured confidence threshold.", body_style)
        )
    elements.append(Spacer(1, 8))

    # 6. Smart Preliminary Recommendations
    elements.append(Paragraph("Preliminary Inspection Recommendations", section_style))
    for rec in recommendations:
        elements.append(
            Paragraph(
                f"<b>[{rec.get('priority', 'Info')}] {rec.get('title', '')}</b> — {rec.get('action', '')}",
                body_style,
            )
        )
        elements.append(Spacer(1, 3))

    # 7. Engineering Disclaimer & Processing Metadata
    elements.append(Spacer(1, 6))
    meta_line = (
        f"Image Resolution: {processing_metadata.get('original_width', '-')}"
        f"x{processing_metadata.get('original_height', '-')} | "
        f"Inference Time: {processing_metadata.get('inference_time_ms', '-')} ms | "
        f"CLAHE Enhanced: {processing_metadata.get('clahe_applied', '-')}"
    )
    elements.append(Paragraph(meta_line, disclaimer_style))
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(f"<i>{SEVERITY_DISCLAIMER}</i>", disclaimer_style))

    doc.build(
        elements,
        onFirstPage=lambda c, d: _draw_page_footer(c, d, generated_at, analysis_code),
        onLaterPages=lambda c, d: _draw_page_footer(c, d, generated_at, analysis_code),
    )
    return output_pdf_path
