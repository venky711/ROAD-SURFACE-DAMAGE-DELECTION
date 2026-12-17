import { useEffect, useState } from "react";
import { Cpu, Database, FileCheck2, Layers, ShieldCheck } from "lucide-react";
import { api } from "../services/api";

export default function AboutPage() {
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    api
      .getModelMetrics()
      .then(setModelInfo)
      .catch(() => {});
  }, []);

  const metrics = modelInfo?.metrics;

  return (
    <div className="space-y-6 max-w-5xl">
      <div className="card-surface p-6 space-y-3">
        <h2 className="text-xl font-bold tracking-tight">
          AI-Based Road Surface Damage Analysis and Monitoring System
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
          An end-to-end computer vision and deep learning platform designed for automated road
          surface distress screening. The system combines OpenCV image enhancement (bilateral
          denoising + LAB-space CLAHE contrast normalization) with Ultralytics YOLOv8 object
          detection, multi-frame IoU video tracking, preliminary visual severity estimation, and
          automated ReportLab PDF inspection reporting.
        </p>
      </div>

      {/* Pipeline Steps */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        {[
          {
            icon: Layers,
            title: "1. OpenCV Preprocessing",
            desc: "EXIF normalization, blur/brightness checks, bilateral denoising, and CLAHE contrast enhancement.",
          },
          {
            icon: Cpu,
            title: "2. YOLOv8 Detection",
            desc: "Multi-class detection with NMS filtering across Potholes, Longitudinal, Transverse & Alligator cracks.",
          },
          {
            icon: ShieldCheck,
            title: "3. Preliminary Severity",
            desc: "Estimates LOW / MEDIUM / HIGH / CRITICAL based on visual area ratio, class risk, and confidence.",
          },
          {
            icon: FileCheck2,
            title: "4. Storage & PDF Report",
            desc: "Persists inspection metrics to SQLite and generates a downloadable ReportLab PDF report.",
          },
        ].map(({ icon: Icon, title, desc }) => (
          <div key={title} className="card-surface p-5 space-y-2">
            <div className="h-9 w-9 rounded-xl bg-sky-500/15 text-sky-500 flex items-center justify-center">
              <Icon className="h-5 w-5" />
            </div>
            <h3 className="text-sm font-bold">{title}</h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">{desc}</p>
          </div>
        ))}
      </div>

      {/* Model Evaluation Metrics */}
      <div className="card-surface p-6 space-y-4">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-cyan-500" />
            <h3 className="text-sm font-bold">Model Evaluation &amp; RDD2022 Dataset Metrics</h3>
          </div>
          <span className="font-mono text-xs text-slate-500">
            {modelInfo?.model_loaded
              ? `${modelInfo.model_task?.toUpperCase()} • ${modelInfo.model_input_size}px • ${(
                  (modelInfo.model_params || 0) / 1e6
                ).toFixed(1)}M params`
              : "Weights Not Loaded"}
          </span>
        </div>

        {modelInfo?.raw_classes && Object.keys(modelInfo.raw_classes).length > 0 && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-navy-800/50 p-3.5 text-xs space-y-1">
            <p className="font-semibold">Trained YOLO Model Classes (Verified from Checkpoint):</p>
            <p className="font-mono text-[11px] text-sky-500">
              {Object.values(modelInfo.raw_classes).join(" • ")}
            </p>
            <p className="text-[11px] text-slate-500">
              Dataset: {modelInfo.training_dataset} • Surface deterioration &amp; thin-crack pixel
              masks are supplemented by the OpenCV structural analyzer when enabled.
            </p>
          </div>
        )}

        {metrics && metrics.precision !== undefined ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            {[
              { label: "Precision", value: `${(metrics.precision * 100).toFixed(2)}%` },
              { label: "Recall", value: `${(metrics.recall * 100).toFixed(2)}%` },
              { label: "mAP@50", value: `${(metrics.mAP50 * 100).toFixed(2)}%` },
              { label: "mAP@50-95", value: `${(metrics.mAP50_95 * 100).toFixed(2)}%` },
            ].map((m) => (
              <div
                key={m.label}
                className="rounded-xl bg-slate-50 dark:bg-navy-800 p-4 border border-slate-200 dark:border-slate-700"
              >
                <p className="text-xs text-slate-500">{m.label}</p>
                <p className="text-2xl font-extrabold text-sky-500 mt-1">{m.value}</p>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-navy-800/60 p-4 text-xs text-slate-600 dark:text-slate-300 space-y-2">
            <p className="font-semibold">
              {metrics?.source_repo
                ? `Pretrained Weights Loaded from ${metrics.source_repo}`
                : "Evaluation Metrics Not Yet Populated"}
            </p>
            <p>
              {metrics?.note ||
                "Run training/evaluate.py against your labeled RDD2022 validation or test split to compute and display verified Precision, Recall, mAP50, and mAP50-95 metrics."}
            </p>
          </div>
        )}

        <div className="text-xs text-slate-500 dark:text-slate-400 space-y-1 pt-2 border-t border-slate-200 dark:border-slate-800">
          <p>
            <strong>RDD2022 Canonical Mapping:</strong> D00 → Longitudinal crack • D10 → Transverse
            crack • D20 → Alligator crack • D40 → Pothole
          </p>
          <p>
            <strong>Engineering Limitations:</strong> Single-camera 2D images lack intrinsic depth
            calibration; severity estimates and damaged area percentages are preliminary visual
            indicators, not certified civil engineering assessments.
          </p>
        </div>
      </div>
    </div>
  );
}
