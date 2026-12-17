"""
Train a YOLOv8 road surface damage detector and export weights + evaluation metrics.

Usage:
    python training/train.py --data dataset/rdd2022.yaml --model yolov8n.pt --epochs 50
"""

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_DEST = PROJECT_ROOT / "backend" / "weights" / "road_damage_yolov8.pt"
DEFAULT_METRICS_DEST = PROJECT_ROOT / "backend" / "weights" / "metrics.json"


def train_model(
    data_yaml: Path,
    base_model: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    project_name: str,
) -> None:
    """Train YOLOv8 on the configured road damage dataset and save weights + metrics."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device or None,
        project=str(PROJECT_ROOT / "training" / "runs"),
        name=project_name,
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed without best.pt at {best_pt}")

    DEFAULT_WEIGHTS_DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, DEFAULT_WEIGHTS_DEST)
    print(f"Exported trained weights to: {DEFAULT_WEIGHTS_DEST}")

    # Evaluate on validation/test split and persist metrics.json
    trained_model = YOLO(str(DEFAULT_WEIGHTS_DEST))
    val_metrics = trained_model.val(data=str(data_yaml.resolve()), imgsz=imgsz)

    box = val_metrics.box
    metrics_payload = {
        "model_architecture": base_model,
        "dataset": data_yaml.name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs": epochs,
        "imgsz": imgsz,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "classes": {int(k): str(v) for k, v in trained_model.names.items()},
    }
    DEFAULT_METRICS_DEST.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to: {DEFAULT_METRICS_DEST}")
    print(json.dumps(metrics_payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on road surface damage dataset")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset" / "rdd2022.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--name", type=str, default="rdd2022_yolov8")
    args = parser.parse_args()

    train_model(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project_name=args.name,
    )


if __name__ == "__main__":
    main()
