"""
Model inspection and ground-truth validation module.

Inspects YOLO weights (architecture, classes, input size, validity) and evaluates
predictions against manually labelled YOLO-format ground-truth annotations to report
real Precision, Recall, mAP@50, mAP@50-95, False Positives, and False Negatives.

Usage:
    # Inspect model metadata only
    python training/validate_model.py

    # Validate against manually labelled ground-truth folder (images + YOLO .txt labels)
    python training/validate_model.py --images-dir path/to/val/images --labels-dir path/to/val/labels
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("YOLO_CONFIG_DIR", str(BACKEND_DIR / ".ultralytics"))

from app.services.detector_service import detector_service  # noqa: E402
from app.services.image_processor import preprocess_image_file  # noqa: E402


def _iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def load_yolo_ground_truth(
    label_path: Path, img_w: int, img_h: int, class_names: Dict[int, str]
) -> List[Dict[str, Any]]:
    """Parse normalized YOLO `.txt` labels into pixel boxes + canonical categories."""
    if not label_path.exists():
        return []
    boxes: List[Dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        raw_name = class_names.get(cls_id, str(cls_id))
        boxes.append(
            {
                "category": detector_service.map_class(raw_name),
                "bbox": [x1, y1, x2, y2],
            }
        )
    return boxes


def _compute_ap_at_iou(
    preds_by_img: List[List[Dict[str, Any]]],
    gts_by_img: List[List[Dict[str, Any]]],
    iou_thresh: float,
) -> Tuple[float, int, int, int]:
    """Compute Precision, Recall, AP, TP, FP, FN across a dataset at one IoU threshold."""
    flat_preds: List[Tuple[int, float, str, List[float]]] = []
    total_gt = 0
    matched_gt: Dict[Tuple[int, int], bool] = {}

    for img_idx, (preds, gts) in enumerate(zip(preds_by_img, gts_by_img)):
        total_gt += len(gts)
        for p in preds:
            flat_preds.append((img_idx, float(p["confidence"]), p["category"], p["bbox"]))

    flat_preds.sort(key=lambda x: x[1], reverse=True)
    tps = np.zeros(len(flat_preds), dtype=np.float32)
    fps = np.zeros(len(flat_preds), dtype=np.float32)

    for i, (img_idx, _conf, cat, pbox) in enumerate(flat_preds):
        gts = gts_by_img[img_idx]
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, gt in enumerate(gts):
            if gt["category"] != cat:
                continue
            if matched_gt.get((img_idx, g_idx)):
                continue
            score = _iou(pbox, gt["bbox"])
            if score >= iou_thresh and score > best_iou:
                best_iou = score
                best_gt_idx = g_idx
        if best_gt_idx >= 0:
            matched_gt[(img_idx, best_gt_idx)] = True
            tps[i] = 1.0
        else:
            fps[i] = 1.0

    tp_count = int(np.sum(tps))
    fp_count = int(np.sum(fps))
    fn_count = max(0, total_gt - tp_count)

    if total_gt == 0 or len(flat_preds) == 0:
        return 0.0, tp_count, fp_count, fn_count

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # 101-point COCO-style AP interpolation
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    recall_grid = np.linspace(0, 1, 101)
    ap = float(np.mean([np.max(mpre[mrec >= r]) if np.any(mrec >= r) else 0.0 for r in recall_grid]))
    return ap, tp_count, fp_count, fn_count


def evaluate_ground_truth(
    images_dir: Path,
    labels_dir: Path,
    hybrid: bool = True,
) -> Dict[str, Any]:
    """Run pipeline predictions on labelled validation images and compute genuine metrics."""
    detector_service.ensure_loaded()
    status = detector_service.get_status()
    class_names = {int(k): v for k, v in status["raw_classes"].items()}

    image_files = sorted(
        [p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not image_files:
        raise FileNotFoundError(f"No JPG/PNG images found in '{images_dir}'.")

    preds_by_img: List[List[Dict[str, Any]]] = []
    gts_by_img: List[List[Dict[str, Any]]] = []

    for img_path in image_files:
        pre = preprocess_image_file(img_path)
        h, w = pre.original_bgr.shape[:2]
        res = detector_service.detect_image(
            pre.original_bgr,
            pre.enhanced_bgr,
            pre.scale_x,
            pre.scale_y,
            full_road_analysis=hybrid,
        )
        gt = load_yolo_ground_truth(labels_dir / f"{img_path.stem}.txt", w, h, class_names)
        preds_by_img.append(res.detections)
        gts_by_img.append(gt)

    ap50, tp50, fp50, fn50 = _compute_ap_at_iou(preds_by_img, gts_by_img, 0.50)
    aps = [_compute_ap_at_iou(preds_by_img, gts_by_img, t)[0] for t in np.arange(0.50, 0.96, 0.05)]
    precision = tp50 / max(1, tp50 + fp50)
    recall = tp50 / max(1, tp50 + fn50)

    return {
        "images_evaluated": len(image_files),
        "ground_truth_instances": sum(len(g) for g in gts_by_img),
        "predicted_instances": sum(len(p) for p in preds_by_img),
        "true_positives_iou50": tp50,
        "false_positives_iou50": fp50,
        "false_negatives_iou50": fn50,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mAP50": round(ap50, 4),
        "mAP50_95": round(float(np.mean(aps)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and validate road damage detection model")
    parser.add_argument("--images-dir", type=Path, default=None, help="Validation images directory")
    parser.add_argument("--labels-dir", type=Path, default=None, help="YOLO .txt ground-truth labels dir")
    parser.add_argument("--yolo-only", action="store_true", help="Disable OpenCV hybrid during evaluation")
    args = parser.parse_args()

    detector_service.load_model()
    status = detector_service.get_status()
    report: Dict[str, Any] = {
        "model_inspection": {
            "weights_exists": status["weights_exists"],
            "model_loaded": status["model_loaded"],
            "task": status["model_task"],
            "input_size": status["model_input_size"],
            "parameters": status["model_params"],
            "training_dataset": status["training_dataset"],
            "supported_classes": status["raw_classes"],
            "device": status["device"],
            "status_message": status["status_message"],
        }
    }

    if args.images_dir and args.labels_dir:
        report["ground_truth_evaluation"] = evaluate_ground_truth(
            args.images_dir, args.labels_dir, hybrid=not args.yolo_only
        )
    else:
        report["ground_truth_evaluation"] = (
            "Skipped: pass --images-dir and --labels-dir with manually labelled YOLO .txt "
            "ground-truth annotations to compute verified Precision, Recall, mAP50, mAP50-95, FP, and FN."
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
