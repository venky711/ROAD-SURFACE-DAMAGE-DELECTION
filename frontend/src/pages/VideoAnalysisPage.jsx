import { useEffect, useRef, useState } from "react";
import { useOutletContext } from "react-router-dom";
import {
  AlertTriangle,
  Download,
  Film,
  Loader2,
  Play,
  SlidersHorizontal,
  UploadCloud,
} from "lucide-react";
import { api, resolveMediaUrl } from "../services/api";
import ModelStatusBanner from "../components/ModelStatusBanner";
import SeverityBadge from "../components/SeverityBadge";

export default function VideoAnalysisPage() {
  const { health } = useOutletContext();
  const fileInputRef = useRef(null);
  const pollRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  const [frameSampleRate, setFrameSampleRate] = useState(5);
  const [confidence, setConfidence] = useState(0.25);
  const [iou, setIou] = useState(0.45);

  const [processing, setProcessing] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const handleFilePick = (file) => {
    if (!file) return;
    if (!/\.(mp4|avi|mov)$/i.test(file.name)) {
      setError({ message: "Unsupported video format. Upload an MP4, AVI, or MOV file." });
      return;
    }
    setError(null);
    setResult(null);
    setProgress(null);
    setSelectedFile(file);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    const jobId = `vid_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setProcessing(true);
    setError(null);
    setResult(null);
    setProgress({ percent: 2, status: "uploading", current_frame: 0, total_frames: 0 });

    pollRef.current = setInterval(async () => {
      try {
        const p = await api.getVideoProgress(jobId);
        if (p && p.status !== "unknown") {
          setProgress(p);
        }
      } catch {
        // ignore transient poll error
      }
    }, 650);

    try {
      const data = await api.analyzeVideo(selectedFile, {
        frameSampleRate,
        confidenceThreshold: confidence,
        iouThreshold: iou,
        jobId,
      });
      setResult(data);
    } catch (err) {
      setError({
        message: err.message,
        code: err.code,
        setupSteps: err.setupSteps,
      });
    } finally {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
      setProcessing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold tracking-tight">Video Road Survey Analysis</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
          Configurable frame sampling with IoU-based multi-frame tracking to separate unique
          physical damage observations from frame-level detections
        </p>
      </div>

      <ModelStatusBanner health={health} compact />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 card-surface p-5 space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              if (e.dataTransfer.files?.[0]) handleFilePick(e.dataTransfer.files[0]);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition ${
              dragActive
                ? "border-sky-400 bg-sky-500/10"
                : "border-slate-300 dark:border-slate-700 hover:border-sky-500/60 hover:bg-slate-50 dark:hover:bg-navy-800/40"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
              className="hidden"
              onChange={(e) => handleFilePick(e.target.files?.[0])}
            />
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-cyan-500/15 text-cyan-500 mb-3">
              <UploadCloud className="h-6 w-6" />
            </div>
            <p className="text-sm font-semibold">
              {selectedFile ? selectedFile.name : "Drag & drop road survey video here"}
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Supports MP4, AVI, and MOV up to 150 MB • Click to browse
            </p>
          </div>

          {processing && progress && (
            <div className="rounded-2xl border border-sky-500/30 bg-sky-500/5 p-4 space-y-2.5">
              <div className="flex items-center justify-between text-xs font-semibold">
                <span className="flex items-center gap-2 text-sky-500">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Status: {String(progress.status || "processing").toUpperCase()}
                </span>
                <span className="font-mono">{progress.percent ?? 0}%</span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-navy-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-500 to-cyan-400 transition-all duration-300"
                  style={{ width: `${progress.percent ?? 0}%` }}
                />
              </div>
              <div className="flex flex-wrap justify-between gap-2 text-[11px] font-mono text-slate-500 dark:text-slate-400">
                <span>
                  Frames: {progress.current_frame || 0} / {progress.total_frames || "?"}
                </span>
                <span>Unique Tracked: {progress.unique_observations || 0}</span>
                <span>Frame Detections: {progress.frame_level_detections || 0}</span>
              </div>
            </div>
          )}
        </div>

        <div className="lg:col-span-5 card-surface p-5 flex flex-col justify-between gap-5">
          <div className="space-y-4">
            <div className="flex items-center gap-2 text-sm font-bold">
              <SlidersHorizontal className="h-4 w-4 text-cyan-500" />
              Sampling &amp; Detection Controls
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span>Frame Sample Rate (every Nth frame)</span>
                <span className="font-mono text-cyan-500">1 / {frameSampleRate} frames</span>
              </div>
              <input
                type="range"
                min="1"
                max="15"
                step="1"
                value={frameSampleRate}
                onChange={(e) => setFrameSampleRate(parseInt(e.target.value, 10))}
                className="w-full accent-cyan-500"
              />
              <p className="text-[11px] text-slate-500 mt-1">
                Lower values inspect more frames; higher values speed up long dashcam videos.
              </p>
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
          </div>

          <button
            onClick={handleAnalyze}
            disabled={!selectedFile || processing}
            className="btn-primary w-full py-3"
          >
            {processing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Processing Video...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Analyse Video
              </>
            )}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-5 text-sm text-rose-700 dark:text-rose-200 space-y-2">
          <div className="flex items-center gap-2 font-bold">
            <AlertTriangle className="h-5 w-5 text-rose-500" />
            {error.code === "MODEL_NOT_CONFIGURED"
              ? "AI Model Weights Not Configured"
              : "Video Processing Error"}
          </div>
          <p className="text-xs leading-relaxed">{error.message}</p>
        </div>
      )}

      {result && (
        <div className="space-y-6">
          <div className="card-surface p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Film className="h-5 w-5 text-cyan-500" />
                <div>
                  <h3 className="text-sm font-bold">Annotated Road Survey Video</h3>
                  <p className="text-xs text-slate-500">
                    {result.processing_metadata?.total_frames} total frames •{" "}
                    {result.processing_metadata?.sampled_frames} sampled •{" "}
                    {result.processing_metadata?.processing_time_seconds}s processing time
                  </p>
                </div>
              </div>
              <a
                href={`${resolveMediaUrl(result.processed_url)}?download=1`}
                download
                className="btn-primary text-xs"
              >
                <Download className="h-4 w-4" />
                Download Processed Video
              </a>
            </div>

            <div className="rounded-2xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-black">
              <video
                controls
                className="w-full max-h-[480px] mx-auto"
                src={resolveMediaUrl(result.processed_url)}
              />
            </div>
          </div>

          {/* Separate Unique vs Frame-Level Counts */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
            <div className="card-surface p-4 border-sky-500/30">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Unique Damage Observations
              </p>
              <p className="text-2xl font-extrabold text-sky-500 mt-1">
                {result.unique_damage_observations}
              </p>
              <p className="text-[11px] text-slate-500">Deduplicated via IoU tracker</p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Frame-Level Detections</p>
              <p className="text-2xl font-extrabold mt-1">{result.frame_level_detections}</p>
              <p className="text-[11px] text-slate-500">Raw detections across frames</p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Primary Class</p>
              <p className="text-base font-bold mt-1.5 truncate">{result.primary_category}</p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Avg Confidence</p>
              <p className="text-2xl font-extrabold mt-1">
                {(result.average_confidence * 100).toFixed(1)}%
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Overall Severity</p>
              <div className="mt-2">
                <SeverityBadge severity={result.overall_severity} size="lg" />
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 card-surface overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800">
                <h3 className="text-sm font-bold">Tracked Unique Damage Observations</h3>
              </div>
              {result.detections.length === 0 ? (
                <p className="p-6 text-sm text-slate-500">
                  No road damage observations exceeded the confidence threshold.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 dark:bg-navy-800/60 uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2.5">Track #</th>
                        <th className="px-4 py-2.5">Category</th>
                        <th className="px-4 py-2.5">Frames Seen</th>
                        <th className="px-4 py-2.5">Avg Conf.</th>
                        <th className="px-4 py-2.5">Worst Severity</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                      {result.detections.map((d) => (
                        <tr key={d.id}>
                          <td className="px-4 py-2.5 font-mono">#{d.track_id ?? d.id}</td>
                          <td className="px-4 py-2.5 font-semibold">{d.category}</td>
                          <td className="px-4 py-2.5">{d.frames_observed ?? 1}</td>
                          <td className="px-4 py-2.5">{(d.confidence * 100).toFixed(1)}%</td>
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

            <div className="lg:col-span-5 card-surface p-5 space-y-3">
              <h3 className="text-sm font-bold">Preliminary Survey Recommendations</h3>
              {result.recommendations.map((rec, i) => (
                <div
                  key={i}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-navy-800/50 p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold">{rec.title}</span>
                    <SeverityBadge severity={rec.severity} />
                  </div>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1">{rec.action}</p>
                </div>
              ))}
              <p className="text-[11px] text-slate-500 pt-2 border-t border-slate-200 dark:border-slate-800">
                {result.disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
