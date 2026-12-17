"""
Convert RDD2022 Pascal VOC XML annotations into YOLO format and split into train/val/test.

Usage:
    python training/prepare_dataset.py --raw-dir path/to/RDD2022 --out-dir dataset/yolo_rdd2022
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple


RDD_CLASS_TO_ID: Dict[str, int] = {
    "D00": 0,  # Longitudinal crack
    "D10": 1,  # Transverse crack
    "D20": 2,  # Alligator crack
    "D40": 3,  # Pothole
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def convert_voc_xml_to_yolo(xml_path: Path) -> List[str]:
    """Parse Pascal VOC XML and emit normalized `<class_id> <cx> <cy> <w> <h>` lines."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        return []
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        return []

    lines: List[str] = []
    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().upper()
        if label not in RDD_CLASS_TO_ID:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = max(0.0, min(width, float(bnd.findtext("xmin", "0"))))
        ymin = max(0.0, min(height, float(bnd.findtext("ymin", "0"))))
        xmax = max(0.0, min(width, float(bnd.findtext("xmax", "0"))))
        ymax = max(0.0, min(height, float(bnd.findtext("ymax", "0"))))
        if xmax <= xmin or ymax <= ymin:
            continue

        cx = ((xmin + xmax) / 2.0) / width
        cy = ((ymin + ymax) / 2.0) / height
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height
        lines.append(f"{RDD_CLASS_TO_ID[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines


def collect_image_xml_pairs(raw_dir: Path) -> List[Tuple[Path, Path]]:
    """Discover image files paired with matching Pascal VOC XML annotation files."""
    xml_by_stem: Dict[str, Path] = {}
    for xml_file in raw_dir.rglob("*.xml"):
        xml_by_stem[xml_file.stem] = xml_file

    pairs: List[Tuple[Path, Path]] = []
    for img_file in raw_dir.rglob("*"):
        if img_file.suffix.lower() not in IMAGE_EXTS:
            continue
        xml_match = xml_by_stem.get(img_file.stem)
        if xml_match is not None:
            pairs.append((img_file, xml_match))
    return pairs


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    """Create YOLO directory layout, convert annotations, and split deterministically."""
    pairs = collect_image_xml_pairs(raw_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No paired image + VOC XML files found under '{raw_dir}'."
        )

    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, split_pairs in splits.items():
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        kept = 0
        for img_path, xml_path in split_pairs:
            yolo_lines = convert_voc_xml_to_yolo(xml_path)
            shutil.copy2(img_path, img_out / img_path.name)
            (lbl_out / f"{img_path.stem}.txt").write_text(
                "\n".join(yolo_lines), encoding="utf-8"
            )
            kept += 1
        print(f"[{split_name}] prepared {kept} images & labels")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RDD2022 dataset in YOLO format")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Extracted RDD2022 directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dataset/yolo_rdd2022"),
        help="Output YOLO dataset directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_dataset(args.raw_dir, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
