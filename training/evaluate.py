"""
Evaluate trained road damage YOLO weights and update backend/weights/metrics.json.

Usage:
    python training/evaluate.py --weights backend/weights/road_damage_yolov8.pt --data dataset/rdd2022.yaml --split test
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_DEST = PROJECT_ROOT / "backend" / "weights" / "metrics.json"


def evaluate_weights(weights_path: Path, data_yaml: Path, split: str, imgsz: int) -> None:
    """Run Ultralytics validation and save Precision, Recall, mAP50, and mAP50-95."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO(str(weights_path))
    val_res = model.val(data=str(data_yaml.resolve()), split=split, imgsz=imgsz)
    box = val_res.box

    payload = {
        "weights_file": weights_path.name,
        "dataset": data_yaml.name,
        "split": split,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "classes": {int(k): str(v) for k, v in model.names.items()},
    }
    DEFAULT_METRICS_DEST.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_METRICS_DEST.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate road damage YOLO model")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "backend" / "weights" / "road_damage_yolov8.pt",
    )
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset" / "rdd2022.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    evaluate_weights(args.weights, args.data, args.split, args.imgsz)


if __name__ == "__main__":
    main()
