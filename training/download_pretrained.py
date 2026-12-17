"""
Download open-source pretrained RDD2022 YOLOv8 weights.

Defaults to `oracl4/RoadDamageDetection` (`YOLOv8_Small_RDD.pt`) with Hugging Face fallback.

Usage:
    python training/download_pretrained.py
"""

import argparse
import json
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_DEST = PROJECT_ROOT / "backend" / "weights" / "road_damage_yolov8.pt"
DEFAULT_METRICS_DEST = PROJECT_ROOT / "backend" / "weights" / "metrics.json"

GITHUB_DEFAULT_URL = (
    "https://github.com/oracl4/RoadDamageDetection/raw/main/models/YOLOv8_Small_RDD.pt"
)


def download_weights(source_url: str, repo_id: str, filename: str, dest: Path) -> Path:
    """Download pretrained RDD2022 `.pt` weights and verify classes with Ultralytics."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    provenance = source_url

    if source_url and not repo_id:
        print(f"Downloading RDD2022 YOLOv8s weights from {source_url}...")
        urllib.request.urlretrieve(source_url, dest)
    else:
        target_repo = repo_id or "dronefreak/rdd2022-yolov8n"
        files = list_repo_files(target_repo)
        chosen = filename if filename in files else next((f for f in files if f.endswith(".pt")), None)
        if not chosen:
            raise FileNotFoundError(f"No .pt weights found in Hugging Face repo '{target_repo}'.")
        print(f"Downloading '{chosen}' from '{target_repo}'...")
        cached_path = Path(hf_hub_download(repo_id=target_repo, filename=chosen))
        shutil.copy2(cached_path, dest)
        provenance = target_repo

    model = YOLO(str(dest))
    names = getattr(model, "names", {}) or {}
    print(f"Verified model weights at {dest} with classes: {names}")

    meta = {
        "source_repo": provenance,
        "weights_file": dest.name,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "classes": {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else names,
        "note": "Run training/evaluate.py against your RDD2022 test split to populate benchmark precision/recall/mAP.",
    }
    DEFAULT_METRICS_DEST.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained RDD2022 YOLO weights")
    parser.add_argument("--url", type=str, default=GITHUB_DEFAULT_URL)
    parser.add_argument("--repo", type=str, default="")
    parser.add_argument("--filename", type=str, default="best.pt")
    parser.add_argument("--dest", type=Path, default=DEFAULT_WEIGHTS_DEST)
    args = parser.parse_args()
    download_weights(args.url, args.repo, args.filename, args.dest)


if __name__ == "__main__":
    main()
