import { useRef, useState } from "react";
import { useOutletContext } from "react-router-dom";
import {
  AlertTriangle,
  Columns,
  Download,
  FileText,
  Image as ImageIcon,
  Layers,
  Loader2,
  MapPin,
  Scan,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { api, resolveMediaUrl } from "../services/api";
import ModelStatusBanner from "../components/ModelStatusBanner";
import SeverityBadge from "../components/SeverityBadge";

export default function ImageAnalysisPage() {
  const { health } = useOutletContext();
  const fileInputRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [dragActive, setDragActive] = useState(false);

  const [confidence, setConfidence] = useState(0.25);
  const [iou, setIou] = useState(0.45);
  const [enableDenoise, setEnableDenoise] = useState(true);
  const [enableClahe, setEnableClahe] = useState(true);
  const [enableTiled, setEnableTiled] = useState(true);
  const [enableRoadMask, setEnableRoadMask] = useState(true);
  const [enableCvHybrid, setEnableCvHybrid] = useState(true);

  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [viewMode, setViewMode] = useState("side-by-side");

  const handleFilePick = (file) => {
    if (!file) return;
    const valid = /\.(jpg|jpeg|png)$/i.test(file.name);
    if (!valid) {
      setError({ message: "Unsupported file format. Please upload a JPG, JPEG, or PNG image." });
      return;
    }
    setError(null);
    setResult(null);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) {
      handleFilePick(e.dataTransfer.files[0]);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setAnalyzing(true);
    setError(null);
    try {
      const data = await api.analyzeImage(selectedFile, {
        confidenceThreshold: confidence,
        iouThreshold: iou,
        enableDenoise,
        enableClahe,
        enableTiledInference: enableTiled,
        enableRoadMasking: enableRoadMask,
        enableCvHybrid,
      });
      setResult(data);
      setViewMode("side-by-side");
    } catch (err) {
      setError({
        message: err.message,
        code: err.code,
        setupSteps: err.setupSteps,
      });
    } finally {
      setAnalyzing(false);
    }
  };

  const meta = result?.processing_metadata || {};

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold tracking-tight">Full Road Surface Image Analysis</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
          Road surface segmentation, overlapping tiled YOLOv8 inference, and OpenCV crack/pothole
          hybrid detection
        </p>
      </div>

      <ModelStatusBanner health={health} compact />

      {/* Upload & Parameters */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 card-surface p-5 space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition ${
              dragActive
                ? "border-sky-400 bg-sky-500/10"
                : "border-slate-300 dark:border-slate-700 hover:border-sky-500/60 hover:bg-slate-50 dark:hover:bg-navy-800/40"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              className="hidden"
              onChange={(e) => handleFilePick(e.target.files?.[0])}
            />
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-sky-500/15 text-sky-500 mb-3">
              <UploadCloud className="h-6 w-6" />
            </div>
            <p className="text-sm font-semibold">
              {selectedFile ? selectedFile.name : "Drag & drop road surface image here"}
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Supports JPG, JPEG, and PNG up to 20 MB • Click to browse
            </p>
          </div>

          {previewUrl && !result && (
            <div className="relative overflow-hidden rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-950/30">
              <img
                src={previewUrl}
                alt="Selected road preview"
                className="w-full max-h-72 object-contain mx-auto"
              />
              {analyzing && (
                <div className="absolute inset-0 bg-navy-950/65 backdrop-blur-[2px] flex flex-col items-center justify-center gap-3 text-white">
                  <div className="absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-sky-400/30 to-transparent animate-scanline pointer-events-none" />
                  <Loader2 className="h-8 w-8 animate-spin text-sky-400" />
                  <p className="text-sm font-semibold">
                    Analysing Full Road Surface, Tiles &amp; Cracks...
                  </p>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Pipeline Configuration */}
        <div className="lg:col-span-5 card-surface p-5 flex flex-col justify-between gap-4">
          <div className="space-y-3.5">
            <div className="flex items-center gap-2 text-sm font-bold">
              <SlidersHorizontal className="h-4 w-4 text-sky-500" />
              Detection &amp; Road Analysis Controls
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span>Confidence Threshold</span>
                <span className="font-mono text-sky-500">{(confidence * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min="0.10"
                max="0.85"
                step="0.05"
                value={confidence}
                onChange={(e) => setConfidence(parseFloat(e.target.value))}
                className="w-full accent-sky-500"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span>NMS IoU Threshold</span>
                <span className="font-mono text-sky-500">{iou.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.20"
                max="0.85"
                step="0.05"
                value={iou}
                onChange={(e) => setIou(parseFloat(e.target.value))}
                className="w-full accent-sky-500"
              />
            </div>

            <div className="space-y-2 pt-1">
              <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3.5 py-2 text-xs cursor-pointer">
                <span>Road Surface Segmentation (Exclude Sky/Trees)</span>
                <input
                  type="checkbox"
                  checked={enableRoadMask}
                  onChange={(e) => setEnableRoadMask(e.target.checked)}
                  className="h-4 w-4 accent-sky-500"
                />
              </label>
              <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3.5 py-2 text-xs cursor-pointer">
                <span>Tiled High-Resolution Inference (Small Cracks)</span>
                <input
                  type="checkbox"
                  checked={enableTiled}
                  onChange={(e) => setEnableTiled(e.target.checked)}
                  className="h-4 w-4 accent-sky-500"
                />
              </label>
              <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3.5 py-2 text-xs cursor-pointer">
                <span>OpenCV Crack &amp; Pothole Hybrid Analyzer</span>
                <input
                  type="checkbox"
                  checked={enableCvHybrid}
                  onChange={(e) => setEnableCvHybrid(e.target.checked)}
                  className="h-4 w-4 accent-sky-500"
                />
              </label>
              <div className="grid grid-cols-2 gap-2">
                <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3 py-2 text-xs cursor-pointer">
                  <span>Denoise</span>
                  <input
                    type="checkbox"
                    checked={enableDenoise}
                    onChange={(e) => setEnableDenoise(e.target.checked)}
                    className="h-4 w-4 accent-sky-500"
                  />
                </label>
                <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3 py-2 text-xs cursor-pointer">
                  <span>CLAHE</span>
                  <input
                    type="checkbox"
                    checked={enableClahe}
                    onChange={(e) => setEnableClahe(e.target.checked)}
                    className="h-4 w-4 accent-sky-500"
                  />
                </label>
              </div>
            </div>
          </div>

          <button
            onClick={handleAnalyze}
            disabled={!selectedFile || analyzing}
            className="btn-primary w-full py-3"
          >
            {analyzing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analysing Road Surface...
              </>
            ) : (
              <>
                <Scan className="h-4 w-4" />
                Analyse Image
              </>
            )}
          </button>
        </div>
      </div>

      {/* Honest Error / Model Not Configured Message */}
      {error && (
        <div className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-5 text-sm text-rose-700 dark:text-rose-200 space-y-2">
          <div className="flex items-center gap-2 font-bold">
            <AlertTriangle className="h-5 w-5 text-rose-500" />
            {error.code === "MODEL_NOT_CONFIGURED"
              ? "AI Model Weights Not Configured"
              : "Analysis Error"}
          </div>
          <p className="text-xs leading-relaxed">{error.message}</p>
          {error.setupSteps && (
            <ul className="list-disc list-inside text-xs space-y-1 pt-1 opacity-90">
              {error.setupSteps.map((s, idx) => (
                <li key={idx}>{s}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Results View */}
      {result && (
        <div className="space-y-6">
          {/* Action, Legend & View Toggle Bar */}
          <div className="card-surface p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => setViewMode("side-by-side")}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                    viewMode === "side-by-side"
                      ? "bg-sky-500 text-white"
                      : "bg-slate-100 dark:bg-navy-800 text-slate-600 dark:text-slate-300"
                  }`}
                >
                  <Columns className="h-3.5 w-3.5" />
                  Side-by-Side
                </button>
                <button
                  onClick={() => setViewMode("annotated")}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                    viewMode === "annotated"
                      ? "bg-sky-500 text-white"
                      : "bg-slate-100 dark:bg-navy-800 text-slate-600 dark:text-slate-300"
                  }`}
                >
                  <ImageIcon className="h-3.5 w-3.5" />
                  Full Detection
                </button>
                {result.road_overlay_url && (
                  <button
                    onClick={() => setViewMode("road")}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                      viewMode === "road"
                        ? "bg-sky-500 text-white"
                        : "bg-slate-100 dark:bg-navy-800 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    <MapPin className="h-3.5 w-3.5" />
                    Road Surface Region
                  </button>
                )}
                {result.mask_overlay_url && (
                  <button
                    onClick={() => setViewMode("overlay")}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                      viewMode === "overlay"
                        ? "bg-sky-500 text-white"
                        : "bg-slate-100 dark:bg-navy-800 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    <Layers className="h-3.5 w-3.5" />
                    Detection Overlay
                  </button>
                )}
                {result.preprocessed_url && (
                  <button
                    onClick={() => setViewMode("enhanced")}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                      viewMode === "enhanced"
                        ? "bg-sky-500 text-white"
                        : "bg-slate-100 dark:bg-navy-800 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    Preprocessed
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={`${resolveMediaUrl(result.processed_url)}?download=1`}
                  download
                  className="btn-secondary text-xs"
                >
                  <Download className="h-4 w-4" />
                  Download Processed Image
                </a>
                {result.report_url && (
                  <a
                    href={resolveMediaUrl(result.report_url)}
                    download
                    className="btn-primary text-xs"
                  >
                    <FileText className="h-4 w-4" />
                    Download PDF Report
                  </a>
                )}
              </div>
            </div>

            {/* Color Legend */}
            <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-500 dark:text-slate-400 border-t border-slate-200 dark:border-slate-800 pt-2.5">
              <span className="font-semibold text-slate-700 dark:text-slate-300">Color Key:</span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-red-500" /> Potholes
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-yellow-400" /> Cracks (Longitudinal /
                Transverse / Alligator)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-orange-500" /> Surface Deterioration
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-cyan-400" /> Road Surface Region
              </span>
            </div>
          </div>

          {/* Image Comparison */}
          <div className="card-surface p-5">
            {viewMode === "side-by-side" ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                <div className="space-y-2">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Original Uploaded Image
                  </p>
                  <img
                    src={resolveMediaUrl(result.original_url)}
                    alt="Original road"
                    className="w-full max-h-[420px] object-contain rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-950/30"
                  />
                </div>
                <div className="space-y-2">
                  <p className="text-xs font-semibold uppercase tracking-wider text-sky-500">
                    Full Image Damage Detection (Boxes + Masks)
                  </p>
                  <img
                    src={resolveMediaUrl(result.processed_url)}
                    alt="Processed road damage"
                    className="w-full max-h-[420px] object-contain rounded-xl border border-sky-500/30 bg-slate-950/30"
                  />
                </div>
              </div>
            ) : (
              <div className="space-y-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-sky-500">
                  {viewMode === "road"
                    ? `Identified Road Surface Region (${meta.road_coverage_percentage ?? 100}% of frame)`
                    : viewMode === "overlay"
                    ? "Road Region + Damage Mask & Bounding Box Overlay"
                    : viewMode === "enhanced"
                    ? "OpenCV Preprocessed Frame (Denoise + CLAHE)"
                    : "Full Image Damage Detection"}
                </p>
                <img
                  src={resolveMediaUrl(
                    viewMode === "road" && result.road_overlay_url
                      ? result.road_overlay_url
                      : viewMode === "overlay" && result.mask_overlay_url
                      ? result.mask_overlay_url
                      : viewMode === "enhanced" && result.preprocessed_url
                      ? result.preprocessed_url
                      : result.processed_url
                  )}
                  alt="Analysis visual"
                  className="w-full max-h-[520px] object-contain mx-auto rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-950/30"
                />
              </div>
            )}
          </div>

          {/* Metrics Summary */}
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-4">
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Total Instances</p>
              <p className="text-2xl font-extrabold mt-1">{result.total_detections}</p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                {meta.yolo_detections ?? 0} YOLO • {meta.cv_hybrid_detections ?? 0} CV
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Potholes / Cracks</p>
              <p className="text-2xl font-extrabold mt-1">
                {meta.total_potholes ?? 0} / {meta.total_cracks ?? 0}
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Deterioration: {meta.total_surface_deterioration ?? 0}
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Damaged Pixels</p>
              <p className="text-2xl font-extrabold mt-1">{result.damaged_area_percentage}%</p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Mask: {meta.damage_mask_pixels ?? 0} px
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">BBox / Road Area</p>
              <p className="text-2xl font-extrabold mt-1">
                {meta.damage_bbox_area_percentage ?? result.damaged_area_percentage}%
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Road: {meta.road_surface_pixels ?? "-"} px
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Avg Confidence</p>
              <p className="text-2xl font-extrabold mt-1">
                {(result.average_confidence * 100).toFixed(1)}%
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Tiles: {meta.tiles_processed ?? 0}
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Overall Severity</p>
              <div className="mt-2">
                <SeverityBadge severity={result.overall_severity} size="lg" />
              </div>
              <p className="text-[11px] text-slate-500 mt-1.5">
                {meta.inference_time_ms ?? 0} ms ({meta.inference_device_used || "cpu"})
              </p>
            </div>
          </div>

          {/* Detections & Recommendations */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 card-surface overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
                <h3 className="text-sm font-bold">Detected Damage Instances</h3>
                <span className="font-mono text-xs text-slate-500">
                  {meta.original_width}×{meta.original_height}px
                </span>
              </div>
              {result.detections.length === 0 ? (
                <p className="p-6 text-sm text-slate-500">
                  No damage bounding boxes exceeded the confidence threshold.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 dark:bg-navy-800/60 uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2.5">#</th>
                        <th className="px-4 py-2.5">Damage Category</th>
                        <th className="px-4 py-2.5">Source</th>
                        <th className="px-4 py-2.5">Confidence</th>
                        <th className="px-4 py-2.5">Area %</th>
                        <th className="px-4 py-2.5">Severity</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                      {result.detections.map((d) => (
                        <tr key={d.id}>
                          <td className="px-4 py-2.5 font-mono">{d.id}</td>
                          <td className="px-4 py-2.5 font-semibold">{d.category}</td>
                          <td className="px-4 py-2.5 font-mono text-[11px] text-slate-500">
                            {d.source === "opencv_cv" ? "OpenCV CV" : `YOLO (${d.raw_class})`}
                          </td>
                          <td className="px-4 py-2.5">{(d.confidence * 100).toFixed(1)}%</td>
                          <td className="px-4 py-2.5">{d.area_percentage}%</td>
                          <td className="px-4 py-2.5">
                            <SeverityBadge severity={d.severity} />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="lg:col-span-5 card-surface p-5 space-y-4">
              <h3 className="text-sm font-bold">Smart Preliminary Recommendations</h3>
              <div className="space-y-2.5">
                {result.recommendations.map((rec, i) => (
                  <div
                    key={i}
                    className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-navy-800/50 p-3.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold">{rec.title}</span>
                      <SeverityBadge severity={rec.severity} />
                    </div>
                    <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                      {rec.action}
                    </p>
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 border-t border-slate-200 dark:border-slate-800 pt-3">
                {result.disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
