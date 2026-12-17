# Road Damage Dataset (RDD2022) Configuration

This directory stores dataset YAML definitions and prepared YOLO-format road damage datasets for training and evaluation.

## Recommended Dataset: RDD2022 (Crowdsensing-based Road Damage Dataset)

RDD2022 contains annotated road surface images across multiple countries (Japan, India, Czech Republic, Norway, United States, China) with four primary distress classes:

| Class ID | RDD2022 Code | Canonical System Class | Description |
| :--- | :--- | :--- | :--- |
| `0` | `D00` | Longitudinal crack | Cracks parallel to the road centerline |
| `1` | `D10` | Transverse crack | Cracks perpendicular to the road centerline |
| `2` | `D20` | Alligator crack | Interconnected fatigue cracking pattern |
| `3` | `D40` | Pothole | Bowl-shaped depression in pavement surface |

## Expected YOLO Directory Structure

```text
dataset/
  rdd2022.yaml
  yolo_rdd2022/
    images/
      train/
      val/
      test/
    labels/
      train/
      val/
      test/
```

## Obtaining RDD2022

1. **Official RDD2022 Figshare / GitHub**: Download the raw Pascal VOC archives from `https://github.com/sekilab/RoadDamageDetector` (check dataset license terms before commercial use).
2. **Convert & Split**:
   ```bash
   python training/prepare_dataset.py --raw-dir path/to/RDD2022_extracted --out-dir dataset/yolo_rdd2022
   ```
3. **Train YOLOv8**:
   ```bash
   python training/train.py --data dataset/rdd2022.yaml --epochs 50 --imgsz 640
   ```
4. **Quick Pretrained Weights Setup**:
   If you want to run inference immediately using publicly hosted open-source RDD2022 YOLOv8 weights:
   ```bash
   python training/download_pretrained.py
   ```
