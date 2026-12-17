# AI-Based Road Surface Damage Analysis and Monitoring System

An end-to-end Computer Vision and Deep Learning platform for automated road surface distress detection, preliminary severity estimation, video damage tracking, and PDF inspection reporting.

---

## Key Features

- **OpenCV Image Preprocessing Pipeline**: EXIF orientation normalization, sharpness/brightness/contrast quality checks, aspect-preserving resizing, edge-preserving bilateral noise reduction, and LAB-space CLAHE contrast enhancement.
- **YOLOv8 Road Damage Detection**: Detects and classifies **Potholes**, **Longitudinal cracks**, **Transverse cracks**, **Alligator cracks**, and **Other surface damage** with configurable confidence, NMS IoU thresholds, and class mapping (`backend/weights/class_mapping.json`).
- **Honest Model Handling**: Never fabricates or randomizes detections. When model weights are missing or unconfigured, the API returns a clear `503 MODEL_NOT_CONFIGURED` status and the UI displays setup instructions.
- **Preliminary Visual Severity Estimation**: Estimates `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL` severity from bounding-box area percentage, category risk weight, detection confidence, and spatial span, paired with clear engineering disclaimers.
- **Video Analysis & Multi-Frame Tracking**: Configurable frame sampling (`1/N` frames), real-time progress polling, IoU/proximity tracking separating **Unique Damage Observations** from **Frame-Level Detections**, and H.264 MP4 output for in-browser playback and download.
- **ReportLab PDF Inspection Reports**: One-click downloadable PDF report per image analysis containing Analysis ID, KPI summary, side-by-side original and annotated imagery, vector bar charts, detection table, recommendations, and footer.
- **Modern Enterprise Dashboard**: React + Vite + Tailwind CSS + Chart.js dashboard with Dark/Light theme switching, live search, notification alerts, SQLite detection history filtering, runtime settings persistence, and evaluation metrics display.

---

## Project Structure

```text
Road Surface Damage Analysis System/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI endpoints (/api/health, /api/analyze/*, /api/history, /api/reports/*, /api/settings)
│   │   ├── core/           # Environment config, SQLite DB engine, runtime settings store
│   │   ├── models/         # SQLAlchemy ORM models
│   │   ├── schemas/        # Pydantic v2 request/response schemas
│   │   ├── services/       # OpenCV processor, YOLO detector, severity/recommendations, video tracker, ReportLab PDF
│   │   ├── utils/          # Upload validation and serializers
│   │   └── main.py         # FastAPI entry point
│   ├── tests/              # Pytest unit and integration suite
│   ├── weights/            # YOLO .pt weights, class_mapping.json, metrics.json
│   ├── uploads/            # Stored uploaded media
│   ├── processed/          # Enhanced & annotated output images/videos
│   ├── reports/            # Generated PDF inspection reports
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/     # Charts, severity badges, modals, status banners
│   │   ├── hooks/          # Theme and system health hooks
│   │   ├── layouts/        # Responsive sidebar + top navigation layout
│   │   ├── pages/          # Overview, Image Analysis, Video Analysis, History, Analytics, Reports, Settings, About
│   │   ├── services/       # API client
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── dataset/                # RDD2022 documentation & YOLO dataset YAML
├── training/               # Dataset converter, YOLOv8 train/eval scripts, pretrained downloader
├── START.bat               # Windows one-click launcher for backend + frontend
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.10 or 3.11+
- Node.js 18+ and npm

### 1. Backend Setup
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # Adjust paths/thresholds if needed
```

### 2. Model Weights Setup (RDD2022 YOLOv8)
Option A — Download open-source pretrained RDD2022 YOLOv8 weights (`dronefreak/rdd2022-yolov8n`):
```bash
backend\.venv\Scripts\python.exe training\download_pretrained.py
```

Option B — Train on your own RDD2022 Pascal VOC dataset:
```bash
backend\.venv\Scripts\python.exe training\prepare_dataset.py --raw-dir path\to\RDD2022 --out-dir dataset\yolo_rdd2022
backend\.venv\Scripts\python.exe training\train.py --data dataset\rdd2022.yaml --epochs 50 --imgsz 640
backend\.venv\Scripts\python.exe training\evaluate.py --weights backend\weights\road_damage_yolov8.pt --data dataset\rdd2022.yaml --split test
```

### 3. Frontend Setup
```bash
cd frontend
npm install
```

### 4. Run the Application
**Windows Quick Start:** Double-click `START.bat` from the project root, or run manually:
```bash
# Terminal 1 (Backend)
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 (Frontend)
cd frontend
npm run dev
```
- **Dashboard UI**: `http://localhost:5173`
- **FastAPI Interactive Docs**: `http://127.0.0.1:8000/docs`

---

## Running Tests

```bash
set PYTHONPATH=backend
backend\.venv\Scripts\python.exe -m pytest backend\tests\ -v
```

Frontend production build verification:
```bash
npm --prefix frontend run build
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | System health, OpenCV/Ultralytics status, DB check, model readiness |
| `POST` | `/api/analyze/image` | Upload JPG/PNG image, preprocess, detect damage, store & generate PDF |
| `POST` | `/api/analyze/video` | Upload MP4/AVI/MOV video, sample frames, track unique damage, encode MP4 |
| `GET` | `/api/analyze/video/progress/{job_id}` | Poll real-time video frame processing progress |
| `GET` | `/api/dashboard/stats` | Aggregated KPI counts, category/severity distributions, 7-day trend |
| `GET` | `/api/history` | Search & filter persisted inspection records |
| `GET` | `/api/history/{id}` | Retrieve full analysis record details |
| `DELETE` | `/api/history/{id}` | Delete record and clean up associated files |
| `GET` | `/api/reports/{id}` | Download or preview ReportLab PDF inspection report |
| `GET` / `PUT` | `/api/settings` | View or update runtime inference & preprocessing settings |
| `POST` | `/api/model/reload` | Reload YOLO weights without restarting the server |
| `GET` | `/api/model/metrics` | Retrieve model status and saved evaluation metrics |

---

## Disclaimer

Severity classifications (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) and damaged area percentages are preliminary image-based visual estimates computed from uncalibrated 2D images. They are intended for screening and prioritization only and do not constitute certified civil engineering assessments or real-world physical measurements.
